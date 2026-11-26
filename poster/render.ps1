# Render the poster with PowerPoint: PNG preview, PDF, and a text-fit report.
# Usage: powershell -File code\render.ps1 <pptx> <outdir>
param([string]$pptx, [string]$outdir)
New-Item -ItemType Directory -Force $outdir | Out-Null
$pp = New-Object -ComObject PowerPoint.Application
$p = $pp.Presentations.Open((Resolve-Path $pptx).Path, $true, $false, $false)
$s = $p.Slides(1)
$W = 2400; $H = [int](2400 * $p.PageSetup.SlideHeight / $p.PageSetup.SlideWidth)
$s.Export((Join-Path $outdir "poster.png"), "PNG", $W, $H)
$s.Export((Join-Path $outdir "poster_hi.png"), "PNG", 4800, 2 * $H)
# print-quality PDF (ppFixedFormatTypePDF = 2, ppFixedFormatIntentPrint = 2)
$pdf = Join-Path (Resolve-Path $outdir).Path "poster.pdf"
try {
  [void]$p.GetType().InvokeMember("ExportAsFixedFormat", [Reflection.BindingFlags]::InvokeMethod, $null, $p, @($pdf, 2, 2))
} catch {
  "print-quality export failed, using standard PDF export"; $p.SaveAs($pdf, 32)
}
foreach ($sh in $s.Shapes) {
  if ($sh.HasTextFrame -and $sh.TextFrame.HasText) {
    $bh = $sh.TextFrame.TextRange.BoundHeight
    $diff = $bh - $sh.Height
    if ($diff -gt 1) { "OVERFLOW {0}: text {1:N1} > box {2:N1} (+{3:N1})" -f $sh.Name, $bh, $sh.Height, $diff }
  }
}
# exact text heights for the second layout pass of build_poster.py
$meas = @{}
foreach ($sh in $s.Shapes) {
  if ($sh.HasTextFrame -and $sh.TextFrame.HasText -and -not $sh.Name.StartsWith("Google")) {
    $meas[$sh.Name] = @{ h = $sh.TextFrame.TextRange.BoundHeight; len = $sh.TextFrame.TextRange.Length }
  }
}
$meas | ConvertTo-Json | Out-File -Encoding utf8 (Join-Path $PSScriptRoot "measured_heights.json")
$p.Close(); $pp.Quit()
"done"
