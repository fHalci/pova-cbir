param(
    [string]$Target = "report",
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot

function Find-TeXTool([string]$Name) {
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $miktexBin = Join-Path $env:LOCALAPPDATA "Programs\MiKTeX\miktex\bin\x64\$Name.exe"
    if (Test-Path $miktexBin) { return $miktexBin }
    throw "Required LaTeX tool '$Name' was not found on PATH or in MiKTeX."
}

try {
    if ($Clean) {
        $exts = @("aux", "bbl", "blg", "log", "out", "toc", "fls", "fdb_latexmk", "synctex.gz", "bcf", "run.xml")
        foreach ($ext in $exts) {
            $file = "$Target.$ext"
            if (Test-Path $file) { Remove-Item $file -Force }
        }
        Write-Host "Cleaned auxiliary files for $Target."
        return
    }

    $pdflatex = Find-TeXTool "pdflatex"
    $bibtex   = Find-TeXTool "bibtex"

    Write-Host "[1/4] pdflatex (pass 1)..."
    & $pdflatex -interaction=nonstopmode -halt-on-error "$Target.tex"
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 1 failed (exit code $LASTEXITCODE)." }

    Write-Host "[2/4] bibtex..."
    & $bibtex $Target
    if ($LASTEXITCODE -ne 0) { throw "bibtex failed (exit code $LASTEXITCODE)." }

    Write-Host "[3/4] pdflatex (pass 2)..."
    & $pdflatex -interaction=nonstopmode -halt-on-error "$Target.tex"
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 2 failed (exit code $LASTEXITCODE)." }

    Write-Host "[4/4] pdflatex (pass 3)..."
    & $pdflatex -interaction=nonstopmode -halt-on-error "$Target.tex"
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 3 failed (exit code $LASTEXITCODE)." }

    $pdfPath = Join-Path $PSScriptRoot "$Target.pdf"
    Write-Host "Build succeeded: $pdfPath"
}
finally {
    Pop-Location
}
