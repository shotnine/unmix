# Unmix

Splits a song into vocals and instrumental (and more) on your iPhone, with the MDX-Net models of
[Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui). Nothing is uploaded:
the models download once from UVR's model library and run on the phone's GPU.

- Pick any song or video from Files, a song from your Music library (bought or synced, not Apple Music), or send one to Unmix with **Open in**.
- Models: Inst HQ 3, 4 and 5, Kim Vocal 2, Voc FT, Karaoke 2 (keeps backing vocals), Reverb HQ,
  Crowd HQ, and drums and bass. Any other MDX-Net model UVR knows can be imported as a .onnx file.
- Listen to the stems together, change their levels, and save the mix as you hear it.
- Run a stem through another model, for example a vocal through Reverb HQ.
- Saves WAV (16-bit or 32-bit float) or M4A. Every result is also in the Files app.

With its default settings Unmix gives the same result as UVR's MDX-Net with its default settings:
the same chunking, blending, compensation and second stem. The Linux test (`Dev/`) checks the
network, the STFT and the separation loop against ONNX Runtime and UVR's own PyTorch code.

Keep Unmix open while it separates: iOS doesn't let apps use the GPU in the background, so it
pauses and carries on when you come back.

## Install

Add the AltStore / SideStore source (the shotnine source, with all of shotnine's apps):

https://raw.githubusercontent.com/shotnine/altstore/main/source.json

For this app on its own: `https://raw.githubusercontent.com/shotnine/unmix/main/altstore/source.json`.
Or download the IPA from the [releases](https://github.com/shotnine/unmix/releases).

## Not included

UVR's other networks (Demucs, VR, MDX23C, Roformer and the rest) run on PyTorch and aren't part
of Unmix, nor are ensembles, the de-mudder or UVR's audio tools.

## Credits

Unmix is not made by or connected with Ultimate Vocal Remover. It follows UVR's MDX-Net code
(MIT, © 2022 Ultimate Vocal Remover: Anjok07 and aufr33). MDX-Net by KUIELab and Woosung Choi.
Models by the UVR team, Kimberley Jensen, FoxJoy and KUIELab; each keeps its authors' licence.

## Building

Built on Linux with [xtool](https://github.com/xtool-org/xtool): `./build.sh`. Engine tests:
`cd Dev && swift run -c release unmix-dev <folder with models/ and ref/>` (see `Dev/README.md`).
