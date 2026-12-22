# ocr2md

Convert PDF and image files to Markdown using a local OCR server.

`ocr2md` rasterizes each page of a PDF (or normalizes a standalone image) and
sends it to a locally running [llama.cpp](https://github.com/ggml-org/llama.cpp)
server hosting the `LightOnOCR-3-0.8B` model. The recognized text is written
to a Markdown file next to the input, with YAML front matter recording the
source file, model, and conversion time. PDF output includes styled,
page-numbered HTML markers between pages; image output remains plain Markdown.

It is meant for turning scanned documents, screenshots, and image-based PDFs
into plain Markdown that can be read, searched, or fed to other tools — without
sending your documents to a cloud OCR service.

## Requirements

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- A local OCR server serving an OCR model through an OpenAI-compatible
  chat-completions API (e.g. `llama-server` with the model loaded), reachable
  at `http://127.0.0.1:8080` by default. `ocr2md` does not start, stop, or
  health-check the server — start it yourself before converting.

## Install

### With uv (recommended)

```powershell
uv tool install .
```

This installs the `ocr2md` command on your `PATH`. To upgrade later:

```powershell
uv tool install --force .
```

### With pip

```powershell
pip install .
```

### From source (development)

```powershell
uv sync
```

Then run the CLI from the project directory with `uv run ocr2md ...`, or
install it into the project environment with `uv pip install -e .`.

## Usage

```powershell
ocr2md <file>
```

`<file>` is a PDF (`.pdf`) or image (`.jpg`, `.jpeg`, `.png`) file, or a
wildcard pattern matching several files in one directory, e.g.
`doc-pages*.pdf`. The output is written beside the input with a
` - ocr.md` suffix, overwriting any previous output:

```powershell
ocr2md report.pdf
# -> report - ocr.md
```

### Options

| Option | Description |
|---|---|
| `-j, --jobs N` | Maximum number of pages converted concurrently across all documents (default: saved setting, or `1`). |
| `--pages SPEC` | Convert only the given pages of a **single** PDF. `SPEC` is a comma-separated list of page numbers and ranges, like print dialogs: `1,2,3,7-10,15`. Pages are converted in document order, duplicates are ignored, and the selection is recorded in the output's front matter. Rejected for images and for patterns matching more than one file. |
| `-s, --suffix TEXT` | Insert `TEXT` into the output name: `my document.pdf` becomes `my document - TEXT - ocr.md`, and figure folders become `my document - TEXT/` (e.g. `my document - pages 1-3/`). Applies to every file in a pattern. When `--pages` is given without `-s/--suffix` or `--no-suffix`, you are prompted for a suffix on stderr; an empty answer confirms no suffix. |
| `--no-suffix` | Use the default output name even with `--pages`, skipping the suffix prompt. Mutually exclusive with `-s/--suffix`. |
| `--bbox` | Use the model's grounding prompt and extract `image` and `chart` regions as PNG figures. Each figure is cropped from the page raster and saved in a subfolder named after the input file's stem (e.g. `report/figure-1.png`); `image` figures link with the model's description as alt text, while `chart` figures link with empty alt text and the model's HTML table is removed. All other grounding labels are stripped, keeping only their content; malformed bounding boxes produce warnings. The mode is recorded in the output's front matter as `grounding: true`. This is the default; passing `--bbox` explicitly is a no-op. |
| `--bbox-keep` | Like `--bbox`, but keeps all grounding labels verbatim in the Markdown instead of stripping them. Mutually exclusive with `--bbox` and `--no-bbox`. |
| `--no-bbox` | Disable grounding: use the plain OCR prompt and write the response verbatim, without extracting figures or recording `grounding: true`. Mutually exclusive with `--bbox` and `--bbox-keep`. |
| `--model-url URL` | Base URL of the OCR server (default: saved setting, or `http://127.0.0.1:8080`). |
| `--model-name NAME` | Model name served by the OCR server (default: saved setting, or `LightOnOCR-3-0.8B`). |
| `--version` | Print the version and exit. |
| `-h, --help` | Show help and exit. |

### Examples

Convert a single image:

```powershell
ocr2md scan.png
```

Convert only pages 1, 2, 3, 7–10, and 15 of a PDF:

```powershell
ocr2md --pages '1,2,3,7-10,15' my-document.pdf
```

Give a page-range extraction its own output name so it does not overwrite
other ranges:

```powershell
ocr2md --pages '1-3' -s 'pages 1-3' my-document.pdf
# -> my-document - pages 1-3 - ocr.md
```

Pass `--no-suffix` to skip the interactive suffix prompt and use the
default name.

Convert every PDF in a directory with two concurrent page conversions:

```powershell
ocr2md -j 2 'doc-*.pdf'
```

Use a different OCR server and model:

```powershell
ocr2md --model-url http://192.168.1.147:8080 --model-name LightOnOCR-3-0.8B report.pdf
```

Extract figures with grounding mode (the default):

```powershell
ocr2md report.pdf
# -> report - ocr.md, report/figure-1.png, report/figure-2.png, ...
```

Keep the grounding labels in the Markdown as well:

```powershell
ocr2md --bbox-keep report.pdf
```

Disable grounding and write the plain OCR response verbatim:

```powershell
ocr2md --no-bbox report.pdf
```

## Behavior notes

- At the start of each run, the effective OCR server and model are printed to
  stdout (`OCR server: ...` / `OCR model: ...`). Progress is shown on stderr
  (one line per in-flight document). Warnings and failures are collected and
  printed as a single summary at the end of the run.
- The model URL, model name, and parallelism resolve per field: `--model-url`
  / `--model-name` / `-j` flags first, then the saved settings in
  `~/.config/ocr2md/settings.json` (as `model_url`, `model_name`, and
  `parallel`), then the built-in defaults. When any of these flags is
  supplied, the full resolved configuration is saved to that file (after
  validation, before conversion), so later flag-less runs reuse it. A
  malformed or wrong-typed settings file aborts the run; a valid flag
  overrides a bad stored value for that field.
- A failed document does not stop the others. The exit code is `0` when every
  document converted (warnings are not failures) and `1` otherwise.
- PDF pages that fail to rasterize or return an empty OCR response retain their
  page-break marker, are skipped for OCR text, and produce a warning; the
  document is marked partial.
- If the model exhausts the generation token window (a truncated response),
  the page is retried up to 3 attempts total, waiting 5 seconds between
  attempts. A retry that succeeds is recorded as a note in the end-of-run
  summary; if all attempts truncate, the page is written from the final
  attempt with a warning annotated with the attempt count, and the document
  is marked partial.
- If the OCR server is unreachable, the run fails with an error naming the
  server URL. Pages already written stay on disk.
- `--pages` is validated before any conversion: malformed specs, selections
  for images or multi-file patterns, and pages beyond the document's page
  count all abort the run without creating or modifying any output file.
- A `--pages` run without `-s/--suffix` or `--no-suffix` prompts for a
  suffix before converting; if stdin is closed (non-interactive), the run
  aborts instead of silently using the default name.

## Development

```powershell
uv sync
uv run pytest -q
```

## License

MIT — see [LICENSE](LICENSE).
