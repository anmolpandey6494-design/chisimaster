# ChessLens v3 — Freehand Live Camera Chess Assistant

## What's New in v3
- **No Fixed Box (Full-Frame Freehand Detection):** Powered by OpenCV (`org.opencv:opencv:4.10.0`), ChessLens scans the entire camera view, detects any 2D chessboard even at an angle, flattens it, and projects the yellow move arrow directly onto the board as your hand moves.
- **Built for Slightly Blurry Handheld Cameras:** Uses HD camera frames (`1280x720`), real-time unsharp-mask sharpening, and a retrained TFLite model with motion-blur and defocus-blur augmentation.
- **Voice Move Announcer (Offline TTS):** Speaks moves aloud (e.g., *"Knight, G 1 to F 3"* or *"Castle kingside"*) with a **Voice ON/OFF** toggle and **Repeat Move** button.
- **Custom App Logo:** Includes a golden Chess Knight + emerald camera viewfinder adaptive icon built straight into the APK.
