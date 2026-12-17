from io import BytesIO
from math import log2
import re
from datetime import datetime
from typing import Any
from xml.sax.saxutils import escape as _xml_escape
import pandas as pd
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import BaseDocTemplate, CondPageBreak, Frame, PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.platypus.tableofcontents import TableOfContents
app = FastAPI(title='Data Audit API', description='Dataset quality, leakage, task and model readiness audit', version='1.1.0')
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    # Allows your deployed Vercel website, including Vercel preview URLs.
    allow_origin_regex=r"https://.*[.]vercel[.]app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
MODEL_TASK = {'logistic regression': 'classification', 'decision tree': 'classification', 'random forest': 'classification', 'gradient boosting': 'classification', 'xgboost': 'classification', 'support vector machine (svm)': 'classification', 'k-nearest neighbors (knn)': 'classification', 'naive bayes': 'classification', 'adaboost': 'classification', 'extra trees': 'classification', 'linear regression': 'regression', 'ridge regression': 'regression', 'lasso regression': 'regression', 'elastic net': 'regression', 'decision tree regressor': 'regression', 'random forest regressor': 'regression', 'gradient boosting regressor': 'regression', 'xgboost regressor': 'regression', 'support vector regression (svr)': 'regression', 'k-nearest neighbors regressor': 'regression', 'k-means': 'clustering', 'hierarchical clustering': 'clustering', 'dbscan': 'clustering', 'gaussian mixture model': 'clustering', 'mean shift': 'clustering', 'spectral clustering': 'clustering', 'arima': 'time-series', 'sari
TASK_DISPLAY = {'classification': 'classification', 'regression': 'regression', 'clustering': 'clustering', 'time-series': 'time-series forecasting', 'anomaly': 'anomaly detection', 'dimensionality-reduction': 'dimensionality reduction', 'recommendation': 'recommendation', 'ranking': 'ranking'}
SUPERVISED = {'classification', 'regression', 'ranking', 'recommendation', 'time-series'}

def clean(value: str | None) -> str:
    return str(value or '').strip()

def norm_model(model: str) -> str:
    return re.sub('\\s+', ' ', model.strip().lower())
