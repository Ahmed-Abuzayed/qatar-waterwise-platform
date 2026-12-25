# Troubleshooting

## Installation

**`No matching distribution found` or `requires a different Python`**

The project needs Python 3.12 or newer. Check your version:

```bash
python3 --version
```

If you have several versions, name the right one when you create the environment, for example `python3.13 -m venv .venv`.

**`python: command not found`**

Many Linux systems only have `python3`. Use `python3 -m venv .venv`. Inside the activated environment `python` works.

**`ModuleNotFoundError: No module named 'waterwise'`**

The project itself is not installed, or the environment is not active. Run in the project folder:

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

**Windows**

Activate the environment with `.venv\Scripts\activate`. The other commands are the same. The project was not tested on Windows.

## Data and database

**The dashboard shows "Welcome to Qatar WaterWise"**

The database is still empty. Press "Create the demonstration district" and wait about a minute.

**`The database is not ready. Run: python scripts/generate_demo_data.py and then python scripts/initialize_database.py`**

The API answers with this message and status 503 as long as there is no database. Run both commands, then restart the API.

**`The database is empty. Run first: python scripts/initialize_database.py`**

The evaluation needs the database too. Run the command, then start the evaluation again.

**Start from the beginning**

Both commands replace the old data. Recorded inspections are lost.

```bash
python scripts/generate_demo_data.py
```

```bash
python scripts/initialize_database.py
```

**`Training models, because no matching saved models were found.`**

This is only information. The saved models do not fit the database or the installed packages, so they are trained again. It takes less than a minute.

**`Environment variable WATERWISE_WATER_PRICE must be a number, got 'abc'.`**

A setting in your shell or in the file `.env` is wrong. The allowed settings are listed in `.env.example`.

## Dashboard and API

**`Port 8501 is not available` or `address already in use`**

Another program uses the port. Choose another one:

```bash
streamlit run app/streamlit_app.py --server.port 8502
```

```bash
uvicorn src.waterwise.api.main:app --reload --port 8001
```

**`ModuleNotFoundError: No module named 'src'` when the API starts**

Start `uvicorn` in the main folder of the project.

**The dashboard shows old numbers after a new database was created**

The running app keeps the data in memory. Stop it with Ctrl+C and start it again.

**The page `/docs` of the API stays white**

The page loads its layout from the internet. The API itself also works without a connection, and the [API guide](api.md) has commands for the
terminal.

**The dashboard or the API cannot be opened from another computer**

This is intended, because the prototype has no login. See [Security and privacy](architecture.md#security-and-privacy).

## Uploading a file

| Message | What to do |
|---|---|
| `Missing required column(s): ...` | The file needs a header with `timestamp` and `consumption_l` or `consumption_m3` |
| `No timestamp could be read. ...` | Write dates like `2026-05-31 14:00` |
| `Readings are ... hours apart. ...` | The app needs hourly or finer data, not daily totals |
| `The file is larger than 50 MB. ...` | Upload a shorter period |
| `... Detection needs at least 14 days.` | Upload a longer period. Forecasts need 28 days |

The [data dictionary](data_dictionary.md#uploading-your-own-data) describes the format. `data/sample` has three examples.

## Docker

**`failed to connect to the docker API` or `Cannot connect to the Docker daemon`**

Start Docker Desktop, or the Docker service on Linux.

**`failed to bind host port 127.0.0.1:8501/tcp: address already in use`**

Stop the dashboard or API that you started without Docker, or change the first port number in `docker-compose.yml`.

**The dashboard page does not open after `docker compose up`**

The first start creates the data. The dashboard starts when the step `setup` has finished, after about a minute.

**Start with new data**

This deletes the generated data in the Docker volume, including recorded inspections:

```bash
docker compose down -v
```

```bash
docker compose up --build
```

**Certificate errors during the build**

Some company networks replace certificates. Then `pip` inside the container cannot download packages. Build in another network, or add the
certificate of your company to the image.

## Tests

**The tests are slow**

They train real models on small datasets. The full run takes about three minutes on 4 cores. To run one part:

```bash
python -m pytest tests/test_optimization.py
```

**`test_readme_shows_the_published_results` fails**

The result table in the README does not match `evaluation/results`. This command writes it again:

```bash
python scripts/run_evaluation.py --report-only
```
