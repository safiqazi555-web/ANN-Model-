# ANN Flask Project

## Run the website in VS Code (simple method)

1. Extract this ZIP file.
2. Open the `ANN-Flask-Project` folder in VS Code.
3. Make sure Python is installed on your computer.
4. Open **Terminal → New Terminal** in VS Code.
5. Run this one command:

   ```bash
   python start.py
   ```

The starter automatically installs the required Python libraries, starts Flask, and opens the website in your browser at:

`http://127.0.0.1:7860`

**Keep the VS Code terminal open** while using the website. Press `Ctrl+C` in the terminal to stop it.

### Even easier on Windows

Double-click `RUN_PROJECT.bat` inside the project folder. It does the same thing and opens the website.

## Project files

- `app.py` — Flask website.
- `start.py` — installs dependencies, starts the server, and opens the browser.
- `RUN_PROJECT.bat` — one-click Windows launcher.
- `train_model.py` — ANN training script.
- `holidays_ann_model.pkl` — trained ANN model.
- `holidays_preprocessor.pkl` — fitted preprocessing pipeline.
- `holidays_events.csv` — dataset.
- `templates/index.html` — website page.
- `requirements.txt` — Python libraries.
- `Dockerfile` — deployment configuration.

## Train the model again (only if needed)

```bash
python train_model.py
```

## Notes

- The first run needs an internet connection to install Python libraries.
- Python must already be installed.
- Do not close the terminal while using the website.
- The dataset is imbalanced, so accuracy alone does not fully describe model performance.
