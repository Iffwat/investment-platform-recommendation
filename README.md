# Investment Platform Recommendation

A Flask web application for comparing investment platforms using aspect-based sentiment analysis. The app provides platform recommendations, ABSA review analysis, and dashboard-style sentiment charts from prediction data.

## Features

- Investment platform recommendation based on selected aspects
- Aspect-based sentiment analyzer for user reviews
- Sentiment and rating charts
- Platform comparison endpoints for dashboard visualizations
- Deployment-ready Flask entrypoint with Gunicorn support
- `/health` endpoint for quick deployment checks

## Project Structure

```text
.
|-- app.py
|-- wsgi.py
|-- Procfile
|-- requirements.txt
|-- data/
|   |-- ACSA_Predictions.csv
|   `-- investment_app_aspects.json
|-- static/
|-- templates/
`-- acsa_model_output/        # local model folder, ignored from Git
```

## Local Development

Clone the repository:

```powershell
git clone https://github.com/Iffwat/investment-platform-recommendation.git
cd investment-platform-recommendation
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run the app:

```powershell
python app.py
```

Open:

```text
http://localhost:5000
```

Health check:

```text
http://localhost:5000/health
```

## Model and Data

The app expects these local resources by default:

```text
data/investment_app_aspects.json
data/ACSA_Predictions.csv
acsa_model_output/
```

The trained model folder is intentionally ignored from Git because it is large. For local development, place the model folder at:

```text
acsa_model_output/
```

The model folder should contain files such as:

```text
config.json
model.safetensors
tokenizer_config.json
special_tokens_map.json
vocab.txt
```

You can override paths with environment variables:

```text
ACSA_MODEL_PATH=/path/to/acsa_model_output
ACSA_ASPECTS_PATH=/path/to/investment_app_aspects.json
ACSA_DATA_PATH=/path/to/ACSA_Predictions.csv
```

## Deployment

For platforms such as Render, Railway, or Heroku-style services:

```text
Build command: pip install -r requirements.txt
Start command: gunicorn wsgi:app
```

The app reads the platform-provided `PORT` environment variable automatically.

If the deployment platform cannot include the model folder because of size limits, deploy the web app first and provide the model separately through persistent storage or a mounted path. Then set:

```text
ACSA_MODEL_PATH=/path/to/acsa_model_output
```

## Environment Variables

| Variable | Description | Default |
| --- | --- | --- |
| `PORT` | Server port used by the hosting platform | `5000` |
| `FLASK_DEBUG` | Enables Flask debug mode when set to `true`, `1`, `yes`, or `on` | disabled |
| `ACSA_MODEL_PATH` | Path to the trained ACSA model folder | `./acsa_model_output` |
| `ACSA_ASPECTS_PATH` | Path to aspect keyword JSON file | `./data/investment_app_aspects.json` |
| `ACSA_DATA_PATH` | Path to prediction CSV file | `./data/ACSA_Predictions.csv` |

## Main Routes

| Route | Purpose |
| --- | --- |
| `/` | Home page |
| `/recommendation` | Platform recommendation page |
| `/Absa-Analyzer` | Review analyzer page |
| `/app-analysis` | Analysis dashboard page |
| `/analyze` | POST endpoint for review analysis |
| `/health` | App health check |

## Notes

- `.venv/`, checkpoints, model output, and raw training folders are ignored from Git.
- The app can still start without the trained model, but prediction features will be disabled until `ACSA_MODEL_PATH` points to a valid model folder.
- Keep production debug mode disabled unless troubleshooting.
