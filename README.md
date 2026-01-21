# ML Inference API with FastAPI & Docker

A production-ready, scalable Machine Learning inference API built using **FastAPI**, **scikit-learn**, and **Docker**.  
This service loads a pre-trained ML model at startup and serves predictions via REST endpoints.

---

## 🚀 Features

- FastAPI-based REST API
- Pre-trained scikit-learn model served via `/predict`
- Input validation using Pydantic
- Health check endpoint
- Dockerized with multi-stage builds
- Configurable via environment variables
- Unit & integration tests using pytest
- Interactive API documentation (Swagger UI)

---

## 🧰 Technology Stack

- **Python 3.9**
- **FastAPI**
- **Uvicorn**
- **scikit-learn**
- **NumPy**
- **Pydantic**
- **Docker & Docker Compose**
- **pytest**

---

## 📂 Project Structure

.
├── src/
│ ├── main.py
│ ├── model.py
│ └── schemas.py
├── models/
│ └── my_model.pkl
├── tests/
│ ├── unit/
│ └── integration/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md

yaml
Copy code

---

## ⚙️ Setup & Run (Local)

### 1️⃣ Install dependencies
```bash
pip install -r requirements.txt
2️⃣ Run the API
bash
Copy code
uvicorn src.main:app --reload
API will be available at:

arduino
Copy code
http://localhost:8000
🐳 Run with Docker
bash
Copy code
docker-compose up --build
API:

arduino
Copy code
http://localhost:8000
Swagger Docs:

bash
Copy code
http://localhost:8000/docs
🔌 API Endpoints
✅ Health Check
bash
Copy code
GET /health
Response:

json
Copy code
{ "status": "healthy" }
🔮 Predict
bash
Copy code
POST /predict
Request:

json
Copy code
{
  "data": [[5.1, 3.5, 1.4, 0.2]]
}
Response:

json
Copy code
{
  "predictions": [0]
}
🧪 Running Tests
Run all tests locally
bash
Copy code
python -m pytest tests/
Run tests inside Docker
bash
Copy code
docker-compose exec ml-api pytest tests/
🧠 Design Decisions
FastAPI chosen for performance, validation, and auto documentation

Singleton model loader ensures model loads once

Multi-stage Docker build reduces image size and attack surface

Environment variables used for configuration

Strict validation prevents malformed input

Graceful error handling avoids leaking internal details

🔮 Future Enhancements
Async request batching

Model versioning

Prometheus metrics

CI/CD pipeline (GitHub Actions)

Kubernetes deployment

