# Sports Lab
One repo, one folder per project, each live at `<site>/<folder>/`. The root `index.html` links to them.

## F1: driver vs car (`f1/`)
    cd f1
    pip install -r requirements.txt
    python build.py --selftest   # model check on synthetic data
    python build.py              # downloads data once into cache/, writes data/f1.json (--refresh to re-download)
A ready-made `f1/data/f1.json` is included. Preview from the repo root with `python -m http.server` and open http://localhost:8000.

## Publish
Settings > Pages > Deploy from branch > main / (root). The workflow in `.github/workflows` refreshes the data every Monday.

## Add a project
Make a new folder with its own `index.html` and `data/`, add a link in the root `index.html`, and add its build lines to the workflow.
