const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const previewContainer = document.getElementById('preview-container');
const imagePreview = document.getElementById('image-preview');
const removeBtn = document.getElementById('remove-btn');
const analyzeBtn = document.getElementById('analyze-btn');
const loadingSection = document.getElementById('loading-section');
const loadingText = document.querySelector('#loading-section span');
const reportContent = document.getElementById('report-content');
const classificationsList = document.getElementById('classifications-list');
const modelSelect = document.getElementById('model-select');
const modelStatus = document.getElementById('model-status');
const evalBtn = document.getElementById('eval-btn');
const evalModal = document.getElementById('eval-modal');
const evalResults = document.getElementById('eval-results');
const modalClose = document.getElementById('modal-close');
const sampleCountSelect = document.getElementById('sample-count');

let currentFile = null;
let selectedModel = null;
let loadedModel = null;

// ===== Evaluation =====
evalBtn.addEventListener('click', async () => {
    const sampleCount = parseInt(sampleCountSelect.value) || 0;
    const sampleText = sampleCount === 0 ? 'all 668' : sampleCount;

    evalModal.hidden = false;
    evalResults.innerHTML = `<p class="placeholder">⏳ Evaluating on ${sampleText} samples... Please wait.</p>`;
    evalBtn.disabled = true;
    sampleCountSelect.disabled = true;

    try {
        // Load model if needed first
        if (selectedModel !== loadedModel) {
            evalResults.innerHTML = `<p class="placeholder">⏳ Loading ${selectedModel}...</p>`;
            loadedModel = null; // the server drops the old model before it loads the new one
            const loadResponse = await fetch(`/load-model/${encodeURIComponent(selectedModel)}`, { method: 'POST' });
            if (!loadResponse.ok) throw new Error('Failed to load model');
            loadedModel = selectedModel;
            updateModelStatus();
        }

        evalResults.innerHTML = `<p class="placeholder">⏳ Running evaluation on ${sampleText} samples...</p>`;

        const url = sampleCount > 0 ? `/evaluate?max_samples=${sampleCount}` : '/evaluate?max_samples=0';
        const response = await fetch(url);
        if (!response.ok) throw new Error(`Evaluation failed: ${response.statusText}`);
        const data = await response.json();

        displayEvalResults(data);
    } catch (error) {
        evalResults.innerHTML = `<p style="color: #e74c3c;">Error: ${error.message}</p>`;
    } finally {
        evalBtn.disabled = false;
        sampleCountSelect.disabled = false;
    }
});

const historyBtn = document.getElementById('history-btn');

// ===== History =====
historyBtn.addEventListener('click', async () => {
    evalModal.hidden = false;
    evalResults.innerHTML = '<p class="placeholder">Loading history...</p>';

    try {
        const response = await fetch('/eval-history');
        const data = await response.json();

        if (!data.history || data.history.length === 0) {
            evalResults.innerHTML = '<p class="placeholder">No saved evaluations yet. Run an evaluation first!</p>';
            return;
        }

        displayHistory(data.history);
    } catch (error) {
        evalResults.innerHTML = `<p style="color: #e74c3c;">Error: ${error.message}</p>`;
    }
});

function displayHistory(history) {
    // Sort by timestamp descending (most recent first)
    history = history.slice().reverse();

    let html = '<h4 style="margin: 0 0 1rem 0;">Evaluation History</h4>';
    html += '<div style="max-height: 400px; overflow-y: auto;">';

    history.forEach((item, idx) => {
        const colorClass = item.macro_auc >= 0.8 ? 'good' : (item.macro_auc >= 0.6 ? 'moderate' : 'poor');
        const date = new Date(item.timestamp).toLocaleString();
        const detailsId = `history-details-${idx}`;

        html += `
            <div class="history-item" style="padding: 0.75rem; margin-bottom: 0.5rem; background: var(--bg-color); border-radius: 0.5rem;">
                <div style="display: flex; justify-content: space-between; align-items: center; cursor: pointer;" 
                     onclick="document.getElementById('${detailsId}').hidden = !document.getElementById('${detailsId}').hidden">
                    <div>
                        <strong>${item.model}</strong>
                        <div style="font-size: 0.8rem; color: var(--text-muted); margin-top: 0.2rem;">
                            ${date} | ${item.num_samples} samples
                        </div>
                    </div>
                    <div style="text-align: right;">
                        <span class="metric-value ${colorClass}" style="font-size: 1.1rem;">${item.macro_auc.toFixed(4)}</span>
                        <div style="font-size: 0.7rem; color: var(--text-color); opacity: 0.7;">Macro AUC</div>
                    </div>
                </div>
                
                <div id="${detailsId}" hidden style="margin-top: 0.8rem; border-top: 1px solid var(--border-color); padding-top: 0.5rem;">
                    <h5 style="margin: 0 0 0.5rem 0; font-size: 0.9rem;">Per-Class AUC</h5>
                    <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.3rem; font-size: 0.8rem;">
                        ${Object.entries(item.per_class_auc).map(([label, auc]) => {
            let valClass = '';
            let valDisplay = auc;
            if (typeof auc === 'number') {
                valClass = auc >= 0.8 ? 'good' : (auc >= 0.6 ? 'moderate' : 'poor');
                valDisplay = auc.toFixed(4);
            }
            return `
                                <div style="display: flex; justify-content: space-between;">
                                    <span style="color: var(--text-muted);">${label}</span>
                                    <span class="metric-value ${valClass}">${valDisplay}</span>
                                </div>
                            `;
        }).join('')}
                    </div>
                </div>
            </div>
        `;
    });

    html += '</div>';
    evalResults.innerHTML = html;
}

modalClose.addEventListener('click', () => {
    evalModal.hidden = true;
});

evalModal.addEventListener('click', (e) => {
    if (e.target === evalModal) evalModal.hidden = true;
});

function displayEvalResults(data) {
    let colorClass = data.macro_auc >= 0.8 ? 'good' : (data.macro_auc >= 0.6 ? 'moderate' : 'poor');

    let html = `
        <div class="macro-auc">
            <div style="color: var(--text-muted); font-size: 0.8rem;">Macro AUC</div>
            <div class="metric-value ${colorClass}">${data.macro_auc.toFixed(4)}</div>
        </div>
        <div style="margin-bottom: 0.5rem; color: var(--text-muted); font-size: 0.85rem;">
            Model: ${data.model}<br>
            Samples: ${data.num_samples} | Errors: ${data.num_errors}
        </div>
        <h4 style="margin: 0.5rem 0;">Per-Class AUC</h4>
    `;

    for (const [label, auc] of Object.entries(data.per_class_auc)) {
        let valueClass = '';
        let displayVal = auc;
        if (typeof auc === 'number') {
            valueClass = auc >= 0.8 ? 'good' : (auc >= 0.6 ? 'moderate' : 'poor');
            displayVal = auc.toFixed(4);
        }
        html += `
            <div class="metric-row">
                <span class="metric-label">${label}</span>
                <span class="metric-value ${valueClass}">${displayVal}</span>
            </div>
        `;
    }

    evalResults.innerHTML = html;
}


// ===== Model Selection =====
async function loadModels() {
    try {
        const response = await fetch('/models');
        const data = await response.json();

        modelSelect.innerHTML = '';
        data.models.forEach(m => {
            const opt = document.createElement('option');
            opt.value = m.name;
            opt.textContent = m.display;
            if (data.current && data.current.includes(m.name)) {
                opt.selected = true;
                selectedModel = m.name;
                loadedModel = m.name;
            }
            modelSelect.appendChild(opt);
        });

        if (!selectedModel && data.models.length > 0) {
            selectedModel = data.models[0].name;
        }

        modelSelect.disabled = false;
        updateModelStatus();
    } catch (error) {
        console.error('Error loading models:', error);
        modelSelect.innerHTML = '<option value="">Error loading models</option>';
        modelStatus.textContent = '✗';
        modelStatus.className = 'model-status error';
    }
}

function updateModelStatus() {
    if (selectedModel === loadedModel) {
        modelStatus.textContent = '✓';
        modelStatus.className = 'model-status success';
        modelStatus.title = 'Model loaded';
    } else {
        modelStatus.textContent = '○';
        modelStatus.className = 'model-status pending';
        modelStatus.title = 'Will load on analyze';
    }
}

modelSelect.addEventListener('change', () => {
    selectedModel = modelSelect.value;
    updateModelStatus();
});

// Load models on page load
loadModels();

// ===== Drag & Drop =====
dropZone.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('dragover'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) handleFile(e.target.files[0]);
});

function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please upload an image file.');
        return;
    }
    currentFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
        imagePreview.src = e.target.result;
        dropZone.hidden = true;
        previewContainer.hidden = false;
        analyzeBtn.disabled = false;
    };
    reader.readAsDataURL(file);
}

removeBtn.addEventListener('click', () => {
    currentFile = null;
    fileInput.value = '';
    dropZone.hidden = false;
    previewContainer.hidden = true;
    analyzeBtn.disabled = true;
    reportContent.innerHTML = '<p class="placeholder">Upload an X-ray image to generate findings.</p>';
    classificationsList.innerHTML = '<p class="placeholder">Classification results will appear here.</p>';
});

// ===== Analyze =====
analyzeBtn.addEventListener('click', async () => {
    if (!currentFile) return;

    analyzeBtn.disabled = true;
    loadingSection.hidden = false;
    modelSelect.disabled = true;

    try {
        // Step 1: Load model if needed
        if (selectedModel !== loadedModel) {
            loadingText.textContent = `Loading ${selectedModel}...`;
            reportContent.innerHTML = '<p class="placeholder">Loading model from GCS...</p>';
            classificationsList.innerHTML = '<p class="placeholder">Please wait...</p>';

            loadedModel = null; // the server drops the old model before it loads the new one
            const loadResponse = await fetch(`/load-model/${encodeURIComponent(selectedModel)}`, { method: 'POST' });
            if (!loadResponse.ok) throw new Error('Failed to load model');

            loadedModel = selectedModel;
            updateModelStatus();
        }

        // Step 2: Run inference
        loadingText.textContent = 'Analyzing...';
        reportContent.innerHTML = '<p class="placeholder">Generating report...</p>';
        classificationsList.innerHTML = '<p class="placeholder">Processing...</p>';

        const formData = new FormData();
        formData.append('file', currentFile);

        const response = await fetch('/predict', { method: 'POST', body: formData });
        if (!response.ok) throw new Error(`Server Error: ${response.statusText}`);
        const data = await response.json();
        displayResults(data);

    } catch (error) {
        console.error('Error:', error);
        reportContent.innerHTML = `<p style="color: #e74c3c;">Error: ${error.message}</p>`;
        classificationsList.innerHTML = '<p class="placeholder">Failed to load.</p>';
    } finally {
        analyzeBtn.disabled = false;
        loadingSection.hidden = true;
        modelSelect.disabled = false;
        loadingText.textContent = 'Analyzing...';
    }
});

function displayResults(data) {
    // Report
    reportContent.innerHTML = data.report ? data.report.replace(/\n/g, '<br>') : 'No findings generated.';

    // Classifications
    classificationsList.innerHTML = '';
    data.classifications.forEach(item => {
        const colorClass = item.score > 0.6 ? 'high-prob' : (item.score > 0.3 ? 'med-prob' : 'low-prob');
        const div = document.createElement('div');
        div.className = `classification-item ${colorClass}`;
        div.innerHTML = `
            <div class="class-header">
                <span class="class-label">${item.label}</span>
                <span class="class-score">${item.percentage}</span>
            </div>
            <div class="progress-bar-bg">
                <div class="progress-bar-fill" style="width: ${item.percentage}"></div>
            </div>
        `;
        classificationsList.appendChild(div);
    });
}
