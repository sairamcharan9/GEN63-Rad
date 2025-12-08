# LaTeX Poster Compilation Instructions

## Quick Start

### Option 1: Overleaf (Recommended - Easiest)
1. Go to https://www.overleaf.com
2. Create new project → Upload Project
3. Upload `poster.tex`
4. Click "Recompile"
5. Download PDF

### Option 2: Local LaTeX Installation

#### Windows (MiKTeX)
```powershell
# Install MiKTeX from https://miktex.org/download

# Compile the poster
pdflatex poster.tex
pdflatex poster.tex  # Run twice for references
```

#### Linux (TeX Live)
```bash
# Install TeX Live
sudo apt-get install texlive-full

# Compile
pdflatex poster.tex
pdflatex poster.tex
```

#### macOS (MacTeX)
```bash
# Install MacTeX from https://www.tug.org/mactex/

# Compile
pdflatex poster.tex
pdflatex poster.tex
```

## Required LaTeX Packages

The poster uses:
- `beamer` - Presentation framework
- `beamerposter` - Poster-specific extensions
- `tikz` - Architecture diagrams
- `booktabs` - Professional tables
- `qrcode` - GitHub QR code
- `multicol` - Multi-column lists
- `amsmath` - Math equations

All packages are included in standard TeX distributions.

## Customization Guide

### 1. Update Author Information
Edit lines 19-26:
```latex
\author{
  \textbf{Your Name}\textsuperscript{1}, 
  ...
}
\institute{
  \textsuperscript{1}Your Department, Your University \\
  \texttt{your.email@university.edu}
}
```

### 2. Change Colors
Edit lines 17-19:
```latex
\definecolor{darkblue}{RGB}{0,51,102}      % Header color
\definecolor{lightblue}{RGB}{102,178,255}  % Accent color
\definecolor{orange}{RGB}{255,102,0}       % Classifier block
```

### 3. Adjust Size
For A0 instead of A1, edit line 3:
```latex
\usepackage[orientation=portrait,size=a0,scale=1.24]{beamerposter}
```

### 4. Update GitHub Link
Edit line 302:
```latex
\qrcode[height=1.5cm]{https://github.com/YOUR_USERNAME/AI-chexpert}
```

### 5. Add University Logo
Add after line 1:
```latex
\logo{\includegraphics[height=2cm]{university_logo.png}}
```

## Troubleshooting

### Error: "beamerposter.sty not found"
```bash
# MiKTeX Users
mpm --install=beamerposter

# TeX Live Users
sudo tlmgr install beamerposter
```

### Error: "qrcode.sty not found"
```bash
# MiKTeX
mpm --install=qrcode

# TeX Live
sudo tlmgr install qrcode
```

### PDF Not Updating
- Delete auxiliary files: `*.aux`, `*.log`, `*.out`
- Run `pdflatex` twice (for references)

### Architecture Diagram Not Showing
- Ensure `tikz` package is installed
- Check `\usetikzlibrary{shapes,arrows,positioning,shadows}` line

## Output Specifications

**Poster Dimensions:**
- A1: 594mm × 841mm (23.4" × 33.1")
- A0: 841mm × 1189mm (33.1" × 46.8")

**Resolution:** 300 DPI (PDF is vector, auto-scales)

**File Size:** ~500-800 KB (vector graphics)

## Printing Tips

1. **Professional Print Shop:**
   - Provide PDF file
   - Specify: A1 Portrait, Matte/Glossy finish
   - Cost: ~$30-50

2. **University Print Center:**
   - Usually cheaper ($15-25)
   - Check availability 2 days before

3. **Online Services:**
   - VistaPrint, PrintRunner, Poster Presentations
   - Upload PDF, select size
   - 2-3 day shipping

## Final Checklist

- [ ] Update author names
- [ ] Update university/department
- [ ] Update email addresses
- [ ] Update GitHub link
- [ ] Add university logo (optional)
- [ ] Compile successfully (no errors)
- [ ] Check all tables/figures render correctly
- [ ] Proofread all text
- [ ] Export as PDF (300 DPI)
- [ ] Test print on letter/A4 first
- [ ] Send to print shop 2 days before presentation

## Compilation Output Files

After running `pdflatex poster.tex`, you'll get:
- `poster.pdf` ← **This is your final poster!**
- `poster.aux` (auxiliary, safe to delete)
- `poster.log` (compilation log, safe to delete)
- `poster.out` (hyperlinks, safe to delete)

## Quick Compile Script (Windows)

Save as `compile_poster.ps1`:
```powershell
pdflatex poster.tex
pdflatex poster.tex
Remove-Item *.aux, *.log, *.out -ErrorAction SilentlyContinue
Write-Host "Poster compiled successfully! Check poster.pdf"
```

## Quick Compile Script (Linux/Mac)

Save as `compile_poster.sh`:
```bash
#!/bin/bash
pdflatex poster.tex
pdflatex poster.tex
rm -f *.aux *.log *.out
echo "Poster compiled successfully! Check poster.pdf"
```

Make executable: `chmod +x compile_poster.sh`

## Support & Resources

- **Overleaf Tutorial:** https://www.overleaf.com/learn
- **Beamerposter Examples:** https://www.ctan.org/pkg/beamerposter
- **TikZ Documentation:** https://tikz.dev
- **LaTeX Stack Exchange:** https://tex.stackexchange.com

---

**Estimated Compilation Time:** 5-10 seconds  
**Recommended:** Use Overleaf for quickest results!
