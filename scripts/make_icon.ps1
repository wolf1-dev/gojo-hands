Add-Type -AssemblyName System.Drawing
$outDir = Join-Path $PSScriptRoot "..\GojoHands\Assets.xcassets\AppIcon.appiconset"
$outFile = Join-Path $outDir "icon.png"

$size = 1024
$bmp = New-Object System.Drawing.Bitmap $size, $size
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
$g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
$g.PixelOffsetMode = [System.Drawing.Drawing2D.PixelOffsetMode]::HighQuality

function C([int]$a, [int]$r, [int]$gg, [int]$b) {
    return [System.Drawing.Color]::FromArgb($a, $r, $gg, $b)
}

function Draw-Glow([single]$cx, [single]$cy, [single]$radius, [System.Drawing.Color]$center, [System.Drawing.Color]$edge) {
    $path = New-Object System.Drawing.Drawing2D.GraphicsPath
    $path.AddEllipse($cx - $radius, $cy - $radius, 2 * $radius, 2 * $radius)
    $pgb = New-Object System.Drawing.Drawing2D.PathGradientBrush $path
    $pgb.CenterColor = $center
    $pgb.SurroundColors = [System.Drawing.Color[]]@($edge)
    $g.FillEllipse($pgb, $cx - $radius, $cy - $radius, 2 * $radius, 2 * $radius)
    $pgb.Dispose()
    $path.Dispose()
}

# Background: deep space gradient
$rect = New-Object System.Drawing.Rectangle 0, 0, $size, $size
$bg = New-Object System.Drawing.Drawing2D.LinearGradientBrush $rect, (C 255 7 5 20), (C 255 22 9 52), 55
$g.FillRectangle($bg, $rect)
$bg.Dispose()

# Subtle diagonal light streaks
for ($i = 0; $i -lt 5; $i++) {
    $x = 120 + $i * 190
    $pen = New-Object System.Drawing.Pen (C 14 160 120 255), 40
    $g.DrawLine($pen, $x, -40, $x + 260, $size + 40)
    $pen.Dispose()
}

# Large ambient purple glow
Draw-Glow 512 512 520 (C 110 92 30 200) (C 0 40 10 90)
# Big purple orb
Draw-Glow 512 512 300 (C 255 190 120 255) (C 0 80 20 160)
Draw-Glow 512 512 210 (C 255 225 190 255) (C 0 120 40 220)
Draw-Glow 512 512 120 (C 255 250 240 255) (C 0 170 110 255)
# Blue orb (left)
Draw-Glow 205 620 230 (C 200 60 140 255) (C 0 10 70 255)
Draw-Glow 205 620 125 (C 255 120 190 255) (C 0 30 140 255)
Draw-Glow 205 620 62 (C 255 235 245 255) (C 40 90 200 255)
# Red orb (right)
Draw-Glow 820 400 225 (C 200 255 60 90) (C 0 90 10 20)
Draw-Glow 820 400 122 (C 255 150 120 140) (C 0 200 30 40)
Draw-Glow 820 400 60 (C 255 240 235 245) (C 200 50 50 255)

# Thin orbit ring around the purple orb
$ringPen = New-Object System.Drawing.Pen (C 130 210 170 255), 9
$g.DrawEllipse($ringPen, 512 - 372, 512 - 372, 744, 744)
$ringPen.Dispose()
$ringPen2 = New-Object System.Drawing.Pen (C 70 150 210 255), 5
$g.DrawEllipse($ringPen2, 512 - 420, 512 - 420, 840, 840)
$ringPen2.Dispose()

# Small sparks
$rnd = New-Object System.Random 7
for ($i = 0; $i -lt 26; $i++) {
    $ang = $rnd.NextDouble() * 2 * [Math]::PI
    $rr = 300 + $rnd.NextDouble() * 150
    $sx = 512 + [Math]::Cos($ang) * $rr
    $sy = 512 + [Math]::Sin($ang) * $rr
    $sr = 3 + $rnd.NextDouble() * 7
    $col = if ($i % 3 -eq 0) { C 220 180 140 255 } elseif ($i % 3 -eq 1) { C 220 130 190 255 } else { C 220 255 120 130 }
    $brush = New-Object System.Drawing.SolidBrush $col
    $g.FillEllipse($brush, [single]($sx - $sr), [single]($sy - $sr), [single]($sr * 2), [single]($sr * 2))
    $brush.Dispose()
}

$g.Dispose()
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$bmp.Save($outFile, [System.Drawing.Imaging.ImageFormat]::Png)
$bmp.Dispose()
Write-Output "icon saved: $outFile"
