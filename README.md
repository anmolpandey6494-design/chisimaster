# ChessLens v2 — Live Camera Chess Assistant (Android)

Point your phone camera at a computer screen chessboard, align it inside the green 8x8 frame, pick your side (**White / Black**) and mode (**Basic <1000**, **Humanized**, or **Top Notch**), and ChessLens automatically detects moves in real time and draws a directional yellow arrow over the board.

## Zero-Setup Cloud Build (Live Camera Model + Stockfish 19 Included)

1. Create a new repository on [GitHub](https://github.com/new) (e.g., `ChessLens`).
2. Extract `ChessLens-Android-Project-v2.zip` and upload all files (including `.github/workflows/build-apk.yml`) to your repository.
3. Open the **Actions** tab in GitHub. The workflow automatically:
   - Downloads official 2D chess piece SVGs (`cburnett`, `merida`, `alpha`), trains `piece_classifier.tflite` on 16 Chess.com & Lichess board themes with glare/blur augmentation, and embeds it in `app/src/main/assets/`.
   - Downloads **Stockfish 19 (ARM64)** and embeds it in `app/src/main/jniLibs/arm64-v8a/libstockfish.so`.
   - Compiles `app-debug.apk` with live camera scanning already turned on.
4. Once the build turns green (~4–6 minutes), download `app-debug.apk` from **Artifacts** and install it on your Android phone.
