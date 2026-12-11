# Run by dot-sourcing in Windows PowerShell so the host's installed offline
# System.Speech voice is available: . .\generate_audio.ps1
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$outDir = Join-Path $PSScriptRoot '.audio_build'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$scripts = [ordered]@{
    'pilot_readout' = 'Across twelve monitored roofs, white reflective membranes averaged nine degrees cooler at midday than paired dark roofs; apartments with insulated ceilings also used less cooling energy during the hottest hours.'
    'rain_garden_brief' = 'After a heavy storm, check whether leaves or street grit have covered the rain garden inlet. Clear loose debris by hand, then look for water still pooled the next morning. Keep the planted basin intact, record what you observed, and contact the parks crew if drainage remains slow or stones have shifted.'
    'tool_library_brief' = 'At the Alder Quay Tool Library, residents borrow drills, pruning shears and repair kits for short home projects. Each return is checked for a cracked handle, missing guard or dull blade before the next checkout. A volunteer records maintenance needs, sets unsafe equipment aside, and helps borrowers choose the right tool without assuming prior experience.'
}
$synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
$voice = $synth.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Name -eq 'Microsoft Zira Desktop' } | Select-Object -First 1
if (-not $voice) {
    $synth.Dispose()
    throw 'Microsoft Zira Desktop is not installed. Install an offline English Windows speech voice and update this script to its exact voice name.'
}
$synth.SelectVoice($voice.VoiceInfo.Name)
$synth.Rate = 0
try {
    foreach ($entry in $scripts.GetEnumerator()) {
        $path = Join-Path $outDir ($entry.Key + '.wav')
        $synth.SetOutputToWaveFile($path)
        $synth.Speak($entry.Value)
        $synth.SetOutputToNull()
        Write-Host "Created offline speech: $path"
    }
}
finally {
    $synth.Dispose()
}
