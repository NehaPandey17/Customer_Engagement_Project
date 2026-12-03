# Customer Engagement & Product Utilization Analytics

Local Streamlit dashboard for customer retention analysis based on engagement and product utilization.

## Run

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
streamlit run app.py
```

## Data

The application accepts a workspace CSV/XLSX or an uploaded file. If no data is present, it uses a reproducible synthetic demo dataset. Real datasets must contain:

`CustomerId`, `Surname`, `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`, `Exited`

Binary fields (`HasCrCard`, `IsActiveMember`, `Exited`) must contain 0 or 1. Invalid binary values are excluded during validation.

## Test

```powershell
python -m pytest tests
```

## VS Code

After installing the development requirements, select the project's `.venv` Python interpreter in VS Code.
Press **F5** and choose **Customer Engagement Dashboard (debug)** to launch the Streamlit app under the debugger.
To run tests from VS Code, choose **Tasks: Run Test Task** from the Command Palette.
