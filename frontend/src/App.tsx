import { useRef, useState } from "react";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  Database01Icon,
  Upload04Icon,
  ShieldCheckIcon,
  ChartLineData02Icon,
  Cancel01Icon,
  File01Icon,
  ArrowRight01Icon,
  InformationCircleIcon,
} from "@hugeicons/core-free-icons";

type ModelMap = Record<string, string[]>;
type AnyRecord = Record<string, any>;

const modelOptions: ModelMap = {
  classification: [
    "Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "XGBoost",
    "Support Vector Machine (SVM)", "K-Nearest Neighbors (KNN)", "Naive Bayes", "AdaBoost", "Extra Trees",
  ],
  regression: [
    "Linear Regression", "Ridge Regression", "Lasso Regression", "Elastic Net", "Decision Tree Regressor",
    "Random Forest Regressor", "Gradient Boosting Regressor", "XGBoost Regressor", "Support Vector Regression (SVR)",
    "K-Nearest Neighbors Regressor",
  ],
  clustering: ["K-Means", "Hierarchical Clustering", "DBSCAN", "Gaussian Mixture Model", "Mean Shift", "Spectral Clustering"],
  "time-series": ["ARIMA", "SARIMA", "Exponential Smoothing", "Prophet", "Random Forest (Forecasting)", "XGBoost (Forecasting)", "LSTM"],
  anomaly: ["Isolation Forest", "Local Outlier Factor", "One-Class SVM", "DBSCAN", "Autoencoder"],
  "dimensionality-reduction": ["PCA", "Kernel PCA", "Truncated SVD", "t-SNE", "UMAP", "LDA"],
  recommendation: ["Collaborative Filtering", "Content-Based Filtering", "Matrix Factorization", "K-Nearest Neighbors", "Hybrid Recommendation"],
  ranking: ["Learning to Rank", "RankNet", "LambdaMART", "XGBoost Ranking"],
};

const allModels = Array.from(new Set(Object.values(modelOptions).flat())).sort();

function humanize(value: string | undefined | null) {
  if (!value) return "";
  return value.replace(/[-_]/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
