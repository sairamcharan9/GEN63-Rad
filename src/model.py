import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, SiglipVisionModel, AutoImageProcessor
from peft import LoraConfig, PeftModel, get_peft_model

from conditions import prompt_ids, to_text


class CrossModalAttention(nn.Module):
    """Cross-modal attention layer that forces text to attend to image features.
    This reduces hallucination by grounding text generation in visual content.
    """
    def __init__(self, hidden_size, num_heads=8, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, text_embeds, image_embeds):
        # Text attends to image (query=text, key/value=image)
        attn_out, attn_weights = self.attn(text_embeds, image_embeds, image_embeds)
        # Residual connection + normalization
        return self.norm(text_embeds + self.dropout(attn_out)), attn_weights


class RadiologyVLM(nn.Module):
    # forward() returns a mean loss. Without this the Trainer sees **kwargs, takes the loss as already
    # divided by the accumulation steps, and logs and backpropagates it that many times too large.
    accepts_loss_kwargs = False

    # Trained parts that are saved as <name>.pt next to the LoRA adapter in llm/.
    TRAINED_PARTS = ("classifier", "projector", "cross_modal_attn")
    # The whole model as the Hugging Face Trainer saves it in checkpoint-<step>/.
    RAW_CHECKPOINT = "pytorch_model.bin"
    # How the model was trained to use conditions. A model without this file is the baseline.
    CONDITION_FILE = "conditions.json"

    def __init__(self, model_id="gpt2", vision_model_id="google/siglip-base-patch16-224", use_lora=True):
        super().__init__()
        self.model_id = model_id
        self.vision_model_id = vision_model_id
        
        # Load Language Model
        print(f"Loading LLM: {model_id}")
        self.llm = AutoModelForCausalLM.from_pretrained(model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        
        # Set Padding Token (GPT-2/BioGPT don't have one by default)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.llm.config.pad_token_id = self.tokenizer.eos_token_id
            print(f"Set pad_token to eos_token: {self.tokenizer.pad_token}")
        
        # Load Vision Encoder (frozen)
        print(f"Loading Vision Encoder: {vision_model_id}")
        self.vision_encoder = SiglipVisionModel.from_pretrained(vision_model_id)
        self.vision_encoder.requires_grad_(False)
        self.image_processor = AutoImageProcessor.from_pretrained(vision_model_id)
        
        # Get dimensions
        vision_hidden_size = self.vision_encoder.config.hidden_size
        llm_hidden_size = self.llm.config.hidden_size
        
        # === ANTI-HALLUCINATION ENHANCEMENT 1: 2-Layer MLP Projector ===
        # LLaVA research shows MLP projectors significantly improve vision-language alignment
        self.projector = nn.Sequential(
            nn.Linear(vision_hidden_size, llm_hidden_size),
            nn.GELU(),
            nn.Linear(llm_hidden_size, llm_hidden_size)
        )
        
        # === ANTI-HALLUCINATION ENHANCEMENT 2: Cross-Modal Attention ===
        # Forces generated text to attend to image features, reducing hallucination
        self.cross_modal_attn = CrossModalAttention(llm_hidden_size, num_heads=8)
        
        # Classification Head (14 CheXpert pathologies)
        self.num_labels = 14
        self.classifier = nn.Linear(vision_hidden_size, self.num_labels)
        
        # Weight of positive images per label, set from the training split. Only the loss uses it,
        # so it is not part of the checkpoint.
        self.register_buffer("pos_weight", torch.ones(self.num_labels), persistent=False)
        
        # None: baseline, the decoder gets image and prompt only. Otherwise a dict with `mode`, `names` and
        # `thresholds` (one score cut per finding, None = never listed), which train.py sets at the end; see conditions.py.
        self.condition_config = None
        
        # Loss weights for multitask learning
        self.lm_loss_weight = 0.7
        self.class_loss_weight = 0.2
        self.contrastive_loss_weight = 0.1
        
        if use_lora:
            print("Applying LoRA...")
            peft_config = LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules=["c_attn"] if "gpt2" in model_id else ["q_proj", "v_proj"],
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM"
            )
            self.llm = get_peft_model(self.llm, peft_config)
            self.llm.print_trainable_parameters()
            # Enable gradient checkpointing for memory efficiency
            self.llm.gradient_checkpointing_enable()

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Enable gradient checkpointing for the LLM. Required for HF Trainer compatibility."""
        if hasattr(self.llm, 'gradient_checkpointing_enable'):
            if gradient_checkpointing_kwargs:
                self.llm.gradient_checkpointing_enable(**gradient_checkpointing_kwargs)
            else:
                self.llm.gradient_checkpointing_enable()
    
    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing for the LLM."""
        if hasattr(self.llm, 'gradient_checkpointing_disable'):
            self.llm.gradient_checkpointing_disable()

    def contrastive_grounding_loss(self, image_embeds, text_embeds, text_mask, temperature=0.07):
        """Contrastive loss that aligns text embeddings with source image embeddings.
        This prevents hallucination by ensuring generated text is grounded in the image.
        """
        # Pool embeddings to get single vector per sample
        image_pooled = F.normalize(image_embeds.mean(dim=1), dim=-1)
        # Average over real words only, not over padding
        text_mask = text_mask.unsqueeze(-1).to(text_embeds.dtype)
        text_pooled = F.normalize((text_embeds * text_mask).sum(dim=1) / text_mask.sum(dim=1), dim=-1)
        
        # Compute similarity matrix
        logits = torch.matmul(image_pooled, text_pooled.T) / temperature
        
        # Diagonal should be high (matching pairs)
        labels = torch.arange(logits.size(0), device=logits.device)
        
        # Symmetric loss
        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.T, labels)
        
        return (loss_i2t + loss_t2i) / 2

    def forward(self, pixel_values, input_ids, attention_mask, labels=None, class_labels=None, **kwargs):
        # 1. Extract visual features (frozen encoder)
        with torch.no_grad():
            vision_outputs = self.vision_encoder(pixel_values=pixel_values)
            image_embeds = vision_outputs.last_hidden_state 
            
        # 2. Classification from pooled image features
        image_embeds_pooled = image_embeds.mean(dim=1) 
        class_logits = self.classifier(image_embeds_pooled) 
            
        # 3. Project image to LLM space (2-layer MLP)
        image_embeds_projected = self.projector(image_embeds)
        
        # 4. Get text embeddings
        text_embeds = self.llm.get_input_embeddings()(input_ids)
        
        # 5. Apply cross-modal attention (text attends to image)
        text_embeds_grounded, _ = self.cross_modal_attn(text_embeds, image_embeds_projected)
        
        # 6. Concatenate image + grounded text embeddings
        combined_embeds = torch.cat([image_embeds_projected, text_embeds_grounded], dim=1)
        
        # 7. Create attention masks
        batch_size = pixel_values.shape[0]
        num_patches = image_embeds.shape[1]
        image_mask = torch.ones((batch_size, num_patches), device=attention_mask.device)
        combined_mask = torch.cat([image_mask, attention_mask], dim=1)
        
        # 8. Create labels (ignore image tokens for LM loss)
        if labels is not None:
            image_labels = torch.full((batch_size, num_patches), -100, device=labels.device)
            combined_labels = torch.cat([image_labels, labels], dim=1)
        else:
            combined_labels = None
        
        # 9. Forward through LLM
        outputs = self.llm(
            inputs_embeds=combined_embeds,
            attention_mask=combined_mask,
            labels=combined_labels
        )
        
        # === MULTITASK LOSS COMPUTATION ===
        total_loss = None
        
        # Language modeling loss
        lm_loss = outputs.loss
        if lm_loss is not None:
            total_loss = self.lm_loss_weight * lm_loss
        
        # Classification loss
        if class_labels is not None and class_labels.shape[-1] == self.num_labels:
            # NaN marks an unsure label: average over the known ones only
            known = ~torch.isnan(class_labels)
            targets = torch.where(known, class_labels, torch.zeros_like(class_labels)).float()
            losses = F.binary_cross_entropy_with_logits(
                class_logits, targets, pos_weight=self.pos_weight, reduction="none"
            )
            class_loss = (losses * known).sum() / known.sum().clamp(min=1)
            if total_loss is not None:
                total_loss = total_loss + self.class_loss_weight * class_loss
            else:
                total_loss = self.class_loss_weight * class_loss
        
        # Contrastive grounding loss (anti-hallucination)
        if labels is not None:
            contrastive_loss = self.contrastive_grounding_loss(
                image_embeds_projected, text_embeds_grounded, attention_mask * (labels != -100)
            )
            if total_loss is not None:
                total_loss = total_loss + self.contrastive_loss_weight * contrastive_loss
            else:
                total_loss = self.contrastive_loss_weight * contrastive_loss
        
        # Update outputs with total loss
        if total_loss is not None:
            outputs.loss = total_loss
            
        return outputs

    def generate(self, pixel_values, input_ids=None, max_new_tokens=100, **kwargs):
        """Generate text with anti-hallucination decoding strategies."""
        with torch.no_grad():
            # Extract and project visual features
            vision_outputs = self.vision_encoder(pixel_values=pixel_values)
            image_embeds = vision_outputs.last_hidden_state
            image_embeds_projected = self.projector(image_embeds)
            
            if input_ids is not None:
                text_embeds = self.llm.get_input_embeddings()(input_ids)
                # Apply cross-modal attention for grounding
                text_embeds_grounded, _ = self.cross_modal_attn(text_embeds, image_embeds_projected)
                inputs_embeds = torch.cat([image_embeds_projected, text_embeds_grounded], dim=1)
            else:
                inputs_embeds = image_embeds_projected
            
            # === ANTI-HALLUCINATION DECODING PARAMS ===
            gen_kwargs = {
                "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "do_sample": False,           # Deterministic = more factual
                "num_beams": 4,               # Beam search for quality
                "no_repeat_ngram_size": 3,    # Prevent repetition
                "repetition_penalty": 1.3,    # Stronger repetition penalty
                "length_penalty": 0.8,        # Prefer concise outputs
                "early_stopping": True,       # Stop when all beams finish
            }
            
            # Allow overrides from caller
            gen_kwargs.update(kwargs)

            # generate() embeds every new word itself, so ground those embeddings here, as
            # forward() does. Beams of one image are neighbours, hence repeat_interleave.
            def ground_new_words(module, args, embeds):
                beams = embeds.shape[0] // image_embeds_projected.shape[0]
                images = image_embeds_projected.repeat_interleave(beams, dim=0)
                return self.cross_modal_attn(embeds, images)[0]

            hook = self.llm.get_input_embeddings().register_forward_hook(ground_new_words)
            try:
                return self.llm.generate(
                    inputs_embeds=inputs_embeds,
                    max_new_tokens=max_new_tokens,
                    **gen_kwargs
                )
            finally:
                hook.remove()

    def predict_class(self, pixel_values):
        """Predict pathology classes from image."""
        with torch.no_grad():
            vision_outputs = self.vision_encoder(pixel_values=pixel_values)
            image_embeds = vision_outputs.last_hidden_state
            image_embeds_pooled = image_embeds.mean(dim=1)
            class_logits = self.classifier(image_embeds_pooled)
            return class_logits

    def trainable_counts(self):
        """Trained weights per part. Raises if a part has none, which training would not report by itself."""
        parts = {name: getattr(self, name) for name in self.TRAINED_PARTS}
        parts["llm"] = self.llm
        counts = {name: sum(p.numel() for p in part.parameters() if p.requires_grad) for name, part in parts.items()}
        idle = [name for name, count in counts.items() if count == 0]
        if idle:
            raise RuntimeError(f"These parts would not be trained: {', '.join(idle)}")
        return counts

    def predict_conditions(self, pixel_values):
        """Findings the score layer lists, 0 or 1, with the cuts that train.py set."""
        if self.condition_config is None:
            raise ValueError("This model was trained without conditions")
        if self.condition_config["thresholds"] is None:
            raise ValueError("The score cuts are set at the end of training; this checkpoint is from before that")
        cuts = [float("inf") if t is None else t for t in self.condition_config["thresholds"]]
        scores = torch.sigmoid(self.predict_class(pixel_values))
        return (scores >= torch.tensor(cuts, device=scores.device)).int()

    def write_report(self, pixel_values, prompt="Generate Findings:", listed="predicted", samples=0, **kwargs):
        """Report text for each image.

        `listed` says which findings the decoder is told: "predicted" for the model's own, None to withhold them, or
        0/1 rows to set them, for example to flip one. The baseline model takes no conditions and ignores "predicted".

        With `samples`, each image gets a list of that many reports, drawn at temperature 1 without any decoding
        penalty. Only then is the share of reports that state a finding the probability the model gives it.
        """
        if self.condition_config is None:
            if listed is not None and not isinstance(listed, str):
                raise ValueError("This model was trained without conditions, so it cannot be given any")
            listed = None
        elif isinstance(listed, str):
            listed = self.predict_conditions(pixel_values).tolist()
        if samples:
            kwargs = {**kwargs, "do_sample": True, "temperature": 1.0, "top_k": 0, "top_p": 1.0, "num_beams": 1,
                      "no_repeat_ngram_size": 0, "repetition_penalty": 1.0, "length_penalty": 1.0,
                      "early_stopping": False, "num_return_sequences": samples}
        ids = [prompt_ids(self.tokenizer, prompt, None if listed is None else
                          to_text(listed[i], self.condition_config["names"]))[0] for i in range(len(pixel_values))]
        reports = [None] * len(ids)
        # Inputs of equal length run together, so no padding is needed
        for length in {len(row) for row in ids}:
            rows = [i for i, row in enumerate(ids) if len(row) == length]
            out = self.generate(pixel_values[rows], input_ids=torch.tensor([ids[i] for i in rows],
                                                                           device=pixel_values.device), **kwargs)
            texts = self.tokenizer.batch_decode(out, skip_special_tokens=True)
            for place, i in enumerate(rows):
                reports[i] = texts[place * samples:(place + 1) * samples] if samples else texts[place]
        return reports

    def save_components(self, path):
        """Save every trained part. The frozen vision encoder is the public one, saved for reference."""
        os.makedirs(path, exist_ok=True)
        self.llm.save_pretrained(os.path.join(path, "llm"))
        self.vision_encoder.save_pretrained(os.path.join(path, "vision_encoder"))
        for name in self.TRAINED_PARTS:
            torch.save(getattr(self, name).state_dict(), os.path.join(path, f"{name}.pt"))
        self.save_condition_config(path)

    def save_condition_config(self, path):
        file = os.path.join(path, self.CONDITION_FILE)
        if self.condition_config is not None:
            with open(file, "w") as f:
                json.dump(self.condition_config, f)
        elif os.path.exists(file):
            os.remove(file)  # left by an earlier model in the same folder

    def load_condition_config(self, path):
        """From the model folder, or from the one above for a raw checkpoint-<step>/ folder."""
        for folder in (path, os.path.dirname(os.path.abspath(path))):
            file = os.path.join(folder, self.CONDITION_FILE)
            if os.path.exists(file):
                with open(file) as f:
                    self.condition_config = json.load(f)
                return

    @classmethod
    def check_components(cls, path):
        """Raise if a trained part is missing: a random one would give plausible but false output."""
        if os.path.exists(os.path.join(path, cls.RAW_CHECKPOINT)):
            return  # holds the whole model; load_state_dict() reports any missing part
        needed = [f"{name}.pt" for name in cls.TRAINED_PARTS] + ["llm"]
        missing = [name for name in needed if not os.path.exists(os.path.join(path, name))]
        if missing:
            raise FileNotFoundError(
                f"{path} is not a complete trained model, missing: {', '.join(missing)}. "
                f"Train again, or load a training checkpoint that has {cls.RAW_CHECKPOINT}."
            )

    @classmethod
    def from_checkpoint(cls, path, model_id, vision_model_id, device="cpu"):
        """Load a trained model, ready for inference.

        `path` is a folder from save_components() or a raw training checkpoint.
        """
        cls.check_components(path)
        raw = os.path.join(path, cls.RAW_CHECKPOINT)
        if os.path.exists(raw):
            model = cls(model_id=model_id, vision_model_id=vision_model_id, use_lora=True)
            model.load_state_dict(torch.load(raw, map_location="cpu", weights_only=True, mmap=True))
            model.load_condition_config(path)
            return model.to(device).eval()
        model = cls(model_id=model_id, vision_model_id=vision_model_id, use_lora=False)
        for name in cls.TRAINED_PARTS:
            state = torch.load(os.path.join(path, f"{name}.pt"), map_location="cpu", weights_only=True)
            getattr(model, name).load_state_dict(state)
        model.llm = PeftModel.from_pretrained(model.llm, os.path.join(path, "llm"))
        model.load_condition_config(path)
        return model.to(device).eval()
