# flatpack

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

Makes step-by-step manuals like the ones that come with furniture: line drawings, arrows and short sentences, as a PDF.

There are two ways to make one. Both need [uv](https://docs.astral.sh/uv/), which also fetches Python if it is missing, and Google Chrome, which prints the PDF. Clone this repository and run the commands from its folder. The first one downloads several hundred MB of libraries and can take a few minutes.

## From a 3D file

The program takes the object apart, works out the order in which the pieces go together and draws each step. You write nothing. This makes `stool.pdf`:

```bash
uv run flatpack assemble models/stool.step --title Stool
```

![Assembly steps of a stool, made from its 3D file alone](docs/assembly.png)

It reads `.step`, `.stp` and `.3mf` files, or a folder with one `.stl` for each part. The names of the pieces come from the file. `--up y` says which axis points up, `--steps 24` allows more steps than the usual 16, and `-o` gives the PDF another name or folder.

## From a text file

Here you write the steps and say what each picture shows. The program draws the objects, places them and lays out the pages.

```yaml
title: Fix a wobbly stool
objects:
  stool: ../models/stool.step
steps:
  - do: Turn all four screws until they stop.
    warn: Stop there, or the wood splits.
    show:
      - stool
      - hexkey: {size: 6, into: stool.screw_2, by: tip}
```

This makes `manuals/stool.pdf`, beside the text file:

```bash
uv run flatpack build manuals/stool.yaml
```

![Two pages made from text files: a stool and a drone](docs/steps.png)

The complete examples are [manuals/stool.yaml](manuals/stool.yaml) and [manuals/mini2.yaml](manuals/mini2.yaml). The second one has 24 steps for [brickgauge](../../../brickgauge), a program that measures brick walls, with a drone, a phone and a laptop. A mistake in the file is reported with its step and the words you can use there.

### Objects

The library has tools, fasteners, a laptop, a phone, a drone with its remote controller, a brick wall and plain shapes such as `block` and `cylinder`. `person` is a figure that can hold things.

```bash
uv run flatpack objects                     # names of the objects and of the places on them
uv run flatpack objects --pdf objects.pdf   # the same, drawn
uv run flatpack objects models/stool.step   # the places on a 3D file: its named pieces
```

Anything else comes from a 3D file, listed under `objects` as in the example above. The longer form `{file: stool.step, up: y, points: {knob: [100, 0, 200]}}` turns the file upright and adds places of your own, in millimetres from the middle of the object at floor level. To add an object to the library, write a function in `src/flatpack/things/` that returns its parts in millimetres, and list its places in `POINTS`. `uv run pytest` then checks that the places are on the object.

### The top of the file

`title`, `subtitle` and `language` describe the manual. `cover` is the picture on the front page, and `objects` brings in 3D files. `need` lists what to have at hand: an object and its words, as in `bolt: Four bolts`, or an object with `text`, `count` and `scale`, the size of its picture.

### What a step can say

| Key | Meaning |
|---|---|
| `do` | The sentence beside the number |
| `run` | A command to type, in a grey box |
| `wait`, `ok`, `warn` | Notes under the picture, with a clock, a tick or a warning sign. Several go in a list |
| `right`, `wrong` | Two pictures side by side, one ticked and one crossed out, each with its own `say` |
| `remember` | Instead of `do`: a framed box without a number |
| `section` | On its own: a heading |

### What a picture can show

| Key | Meaning |
|---|---|
| `show` | The objects. Each new one stands to the right of the last |
| `link` | Pairs of places joined by a cable |
| `view` | `front`, `left`, `right`, `back`, `top`, `below`, or two angles |
| `names` | A word beside a place |
| `sizes`, `arrows` | A length or an arrow between two places |
| `screens` | Words, a command or `qr` on the screen of an object |
| `zooms`, `rings` | An enlarged detail, and circles around places |
| `wide` | `true` gives the picture the whole width of the page |

An object takes these settings:

| Setting | Meaning |
|---|---|
| `into`, `off` | On its way into a place or out of it, with an arrow. `by` names the end that goes first and `away` the distance |
| `on`, `right_of`, `left_of`, `before`, `behind`, `above` | Where it stands. `gap` is the space between, `at` a shift |
| `held_by` | In the hand of a person |
| `turn`, `tilt`, `roll`, `lying` | How it is turned |
| `grow` | Drawn larger than it is |
| `along` | The direction of `into` and `off`, when the program picks the wrong one |
| `tone` | `grey`, `dark` or `black` |
| `as` | A second name, for two objects of a kind |

A `person` has a `pose` (`stand`, `point`, `up`, `hold`, `think`, `stop`, `reach` or `phone`), a `face` (`smile`, `flat` or `sad`), a `vest` and a `hat`. With the pose `hold` it can have an `item` in its hands, `pendant` or `laptop`. `flip` turns it the other way.

Pages are A4 unless `paper` says otherwise. `sheet: true` puts everything on one page.

The drawings are kept in `~/.cache/flatpack`, so the second run is quicker. Files that were not used for 30 days are deleted. The variable `FLATPACK_CACHE` names another folder.

## Limits

- Pieces move in straight lines. A step that needs a turn or a bend is drawn as if it did not.
- Pieces that overlap in the 3D file cannot be taken apart, so their place in the order is a guess. Check the manual against the object before you hand it out.
- `.3mf` was tested on one small file only.
- The objects in the library are drawn by eye or from public drawings. They show which part is meant and are no use for measuring.
- It runs on macOS and on Ubuntu 24.04 and 26.04. On Linux it also needs `libgl1`: `sudo apt-get install libgl1`. Nobody has tried it on Windows.

## Licence

MIT, see [LICENSE](LICENSE).
