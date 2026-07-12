# Development

## Backend

```powershell
cd D:\Projects\GDSAgent
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
uvicorn backend.app.main:app --reload
```

## Frontend

```powershell
cd D:\Projects\GDSAgent\frontend
npm install
npm run dev
```

## Tests

```powershell
cd D:\Projects\GDSAgent
.\.venv\Scripts\Activate.ps1
pytest backend\tests
```
