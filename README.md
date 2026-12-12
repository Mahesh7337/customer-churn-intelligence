# Customer Churn Prediction & Retention Intelligence Platform

An end-to-end Machine Learning application that predicts customer churn, explains prediction results, segments customers, and provides data-driven retention recommendations through an interactive dashboard.

## Project Overview

Customer churn is a major challenge for businesses because losing existing customers can affect revenue and long-term growth.

The **Customer Churn Prediction & Retention Intelligence Platform** uses machine learning and predictive analytics to identify customers who are likely to leave a service. It helps users understand churn risk, explore customer behaviour, and identify possible retention actions.

The platform combines machine learning, explainable AI, customer segmentation, and interactive data visualization in one application.

## Key Features

### 1. Customer Churn Prediction
- Predicts whether a customer is likely to churn.
- Calculates individual churn probability.
- Classifies customers into Low, Medium, and High risk categories.
- Uses a trained machine learning pipeline.

### 2. Exploratory Data Analysis
- Analyses customer demographics and service usage.
- Studies contract types, payment methods, tenure, and charges.
- Visualizes churn distribution and customer patterns.
- Provides interactive charts and insights.

### 3. Model Performance Evaluation
- Evaluates machine learning models.
- Displays Accuracy, Precision, Recall, F1-score, ROC-AUC, and PR-AUC when available.
- Includes confusion matrix and classification reports.
- Supports model comparison.

### 4. SHAP Explainability
- Explains why a customer receives a particular churn prediction.
- Identifies important features influencing predictions.
- Provides global and individual customer explanations.
- Helps make machine learning predictions more understandable.

### 5. Customer Segmentation
- Applies K-Means clustering.
- Groups customers based on their characteristics and service usage.
- Analyses customer segment profiles.
- Visualizes customer clusters.

### 6. Retention Recommendation Engine
- Provides rule-based retention recommendations.
- Uses churn risk, customer characteristics, and service information.
- Helps identify customers who may require additional attention.
- Supports tracking recommendation status.

### 7. Prediction History
- Stores previous prediction records.
- Displays historical churn probabilities and risk categories.
- Supports filtering and reviewing prediction details.
- Maintains the model version associated with predictions.

### 8. Model Monitoring
- Displays active model information.
- Presents available model evaluation metrics.
- Monitors prediction activity and risk distribution.
- Provides data quality and model availability information.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Advanced ML | XGBoost, LightGBM |
| Explainable AI | SHAP |
| Customer Segmentation | K-Means Clustering |
| Frontend | Streamlit |
| Backend | FastAPI |
| Database | SQLite, PostgreSQL |
| ORM | SQLAlchemy |
| Database Migrations | Alembic |
| Testing | Pytest |
| Code Quality | Ruff |
| Deployment | Docker, Hugging Face Spaces |
| Version Control | Git, GitHub |

## Project Architecture

```text
Customer-Churn-Intelligence/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── artifacts/
│   └── Trained model and ML artifacts
│
├── config/
│   └── Configuration files
│
├── ml/
│   └── Machine learning components
│
├── backend/
│   ├── app/
│   │   └── FastAPI application
│   ├── alembic/
│   └── scripts/
│
├── frontend/
│   ├── app.py
│   ├── components/
│   ├── views/
│   ├── charts/
│   └── assets/
│
├── tests/
│
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── README.md
└── .gitignore
```

*Note: The structure above represents the project's main components. Refer to the actual repository for the complete file structure.*

## Dataset

**Dataset:** IBM Telco Customer Churn Dataset

**Source:** [Kaggle - Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

The dataset contains customer information related to telecommunications services, account details, billing, and churn status.

Important features include:

- CustomerID
- Gender
- SeniorCitizen
- Partner
- Dependents
- Tenure
- PhoneService
- InternetService
- Contract
- PaymentMethod
- MonthlyCharges
- TotalCharges
- Churn

The target variable is `Churn`, which indicates whether a customer has left the service.

## Machine Learning Workflow

The project follows an end-to-end machine learning workflow:

1. Data collection and ingestion.
2. Data cleaning and preprocessing.
3. Exploratory Data Analysis.
4. Feature engineering.
5. Train-test splitting and model training.
6. Model evaluation and comparison.
7. Churn probability prediction.
8. SHAP-based model explanation.
9. Customer segmentation using K-Means.
10. Retention recommendation generation.
11. Prediction storage and monitoring.

## Installation and Setup

### Prerequisites

Install the following:

- Python 3.12
- Git
- Visual Studio Code
- Required Python packages

### 1. Clone the Repository

```bash
git clone https://github.com/Mahesh7337/customer-churn-intelligence.git
```

### 2. Navigate to the Project Directory

```bash
cd customer-churn-intelligence
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Configure Environment Variables

Create a local `.env` file using the project's required configuration.

Example placeholders:

```env
ENVIRONMENT=Development
DATABASE_URL=sqlite:///./churn_dev.db
API_KEY=your_local_api_key
ADMIN_API_KEY=your_local_admin_key
```

Use secure, unique credentials. Never commit your actual `.env` file to GitHub.

### 7. Start the Backend

Open the first terminal:

```bash
uvicorn backend.app.main:app --reload --port 8000
```

Backend URL:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 8. Start the Frontend

Open a second terminal and activate the virtual environment.

Run:

```bash
streamlit run frontend/app.py --server.port 8501
```

Dashboard URL:

```text
http://localhost:8501
```

## Docker Setup

The project includes Docker configuration for containerized deployment.

To build and start the configured services:

```bash
docker compose up --build
```

To stop the services:

```bash
docker compose down
```

Check the project's Docker Compose configuration for the actual service ports and environment requirements.

## Testing

Run the automated test suite:

```bash
python -m pytest -q
```

Check code quality using Ruff:

```bash
python -m ruff check .
```

## Deployment

The project is being prepared for deployment using Hugging Face Spaces with Docker.

Planned deployment workflow:

1. Maintain source code in GitHub.
2. Configure a Docker-based Hugging Face Space.
3. Synchronize the GitHub repository with the Space.
4. Configure required environment variables and secrets.
5. Connect persistent PostgreSQL storage.
6. Deploy and verify the application.

Deployment URL: **To be added after successful deployment.**

GitHub Repository: [Customer Churn Intelligence](https://github.com/Mahesh7337/customer-churn-intelligence)

## Important Considerations

- Model predictions depend on the quality and representativeness of the training dataset.
- The IBM Telco dataset is a static dataset and does not provide a real-time customer event stream.
- Retention recommendations are rule-based suggestions, not proven causal interventions.
- SHAP explanations describe model behaviour and do not establish causation.
- Historical model metrics and predictions should be interpreted in the context of the model version used.

## Future Enhancements

- Real-time customer churn monitoring.
- Automated model retraining.
- Advanced data and prediction drift detection.
- Additional machine learning models.
- Improved customer-level retention strategies.
- Integration with business CRM platforms.
- Production monitoring and alerting.

## Author

**Mahesh Rawate**

MSc Data Science Student

GitHub: [Mahesh7337](https://github.com/Mahesh7337)

---

*Built as a Data Science and Machine Learning project to demonstrate predictive analytics, explainable AI, customer segmentation, and interactive business intelligence.*