# Changelog

What changed in each version of Re:Solution, newest first. To update, close Re:Solution and run the same one-line command you installed it with.

## 1.2.0 (2026-12-20)

### New
- **Natural**, a new quality mode powered by [Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0). It rebuilds crisp, natural texture while keeping colours and shapes close to your picture.
  - The same Balanced, Rich and Gentle levels as Photo-real, with a Creativity dial in nine steps.
  - A fast engine of its own on Apple Silicon (8.8 seconds a tile on an M4 Pro), which also runs on 16 GB Macs, and a PyTorch engine for NVIDIA cards with 16 GB.
  - A one-time 8 GB download, checked and kept out of Time Machine.
- **Same size, cleaned up:** a new size that keeps your picture's size and cleans up noise, compression blocks and softness, in every mode.
- **A brighter, more colourful page:** gradient quality cards, an interactive before-and-after on the first screen, a step-by-step guide, and livelier progress.
- **Command line:** `--json` for scripts, and `--creativity` for Photo-real and Natural.
- **Preview styles** now shows Natural next to Photo-real's levels.

### Better
- Photo-real's tiles blend with smooth raised-cosine ramps, so there's no line where one tile fades into the next.
- Photo-real's 7 GB of downloaded weights are kept out of Time Machine.
- Macs with 48 GB or more keep Photo-real and Natural loaded together.
- A brand-new README with generated charts, ten before-and-after pictures (including six public-domain pictures from The Met), feature comparisons and fresh screenshots, plus a [project website](https://swatisrivastava1010.github.io/re-solution/) with draggable sliders.
- Fixed: pictures you'd added disappeared from the tray after visiting another tab.

### Fixed
- The video library (PyAV) moved off a release that was withdrawn for a memory problem when reading some videos' sound.

## 1.0.0 (2026-10-19)

The first public release: pictures up to 16K and videos to 4K on Apple Silicon Macs and Windows PCs, with Photo-real (SeedVR2), Faithful, Fast and Illustration modes, optional cloud services, auto-suggest, Preview styles, the full-screen compare viewer, every common picture format, Share on Wi-Fi, and one-line installers.
