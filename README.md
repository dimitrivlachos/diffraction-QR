# diffraction-QR

A QR code drawn as a diffraction pattern, as an SVG. Data modules become
round spots that shrink towards the edge the way reflections fade with
resolution; the finder patterns become concentric rings; ice rings,
panel gaps and a centre logo are optional. It still scans.

<p align="center">
  <img src="examples/diamond.svg" width="320"
       alt="A diffraction-styled QR code for www.diamond.ac.uk">
</p>

## Setup

The environment is a project-local mamba one:

    mamba env create -p ./ENV -f environment.yml
    mamba activate ./ENV

The generator itself needs only `qrcode`. The rest of the environment is
the decode check (`cairosvg`, `numpy`, `pillow`, `scipy`, `zxing-cpp`),
the tests and the linter.

## Usage

    python diffraction.py https://www.diamond.ac.uk \
        --size-mm 30 --logo --check -o examples/diamond.svg

`--size-mm` is the printed side of the code, quiet zone included, and
`--check` reports how much blur the result survives. `examples/diamond.sh`
runs exactly this.

Every styling feature can be switched off on its own:

| Option | Effect |
| --- | --- |
| `--falloff {wilson,radial,none}` | How spot size falls off from the centre; `wilson` follows a Wilson plot at each module's resolution. |
| `--ice-rings` / `--no-ice-rings` | Pale rings at the reflections of hexagonal ice, with larger spots where they cross one. |
| `--streaks` / `--no-streaks` | Spots streaked across the radius, as on a rotation image. |
| `--panel-gaps` / `--no-panel-gaps` | The dead strips between the modules of an Eiger2 XE 16M. |
| `--speckle` / `--no-speckle` | Faint background speckle in the light modules. |
| `--logo [FILE]` | A logo in the centre: a square SVG or a raster image. With no path it is the Diamond logo. |
| `--logo-size FRACTION` | Logo diameter as a fraction of the code's width; 0.3 by default. |
| `--seed SEED` | Seed for the jitter and the speckle. |

## Why it still scans

A decoder finds the three finder patterns by their 1:1:3:1:1 run of dark
and light, which concentric rings keep along any line through their
centre. It then samples the middle of each module, so a dark module only
has to be dark there: a spot about half a module wide is enough, and
everything outside it is free for styling. The code is encoded at error
correction level H, which repairs up to 30% of the codewords.

The rings and gaps are not placed by eye. The code sits on a virtual
detector at a known distance and wavelength, so each module has a
resolution, and the ice rings fall where hexagonal ice diffracts. The
module docstring in `diffraction.py` has the full argument, including
where it stops working: circular finders fail from version 7, so larger
codes get rounded squares.

## How much margin is left

Every feature spends some of the error correction, and a code that
decodes from a perfect render may have nothing left for a phone camera.
`margin.py` blurs a render until ZXing stops reading it and reports the
blur it survived, in module pitches:

    python margin.py https://www.diamond.ac.uk

A plain square-module code reaches about 0.525 and the default style
0.425; below 0.4 most of the headroom is gone. A logo is the one feature
that fails without warning, so it is budgeted by the share of data
modules it clears and refused above 16%.

Blur is only one kind of damage. Scan a printed proof with a real phone
before sending anything to a printer.

## Tests

    python -m pytest

The suite decodes every styled code it builds, so it takes a couple of
minutes.
