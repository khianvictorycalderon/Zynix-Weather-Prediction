# Zynix Weather Prediction
Predicts tomorrow's weather based on today's weather status.

### Prerequisites
- Python

### Setup
1. Create your virtual environment by running `python -m venv venv`.
2. Activate your virtual environment with `.\venv\Scripts\activate` (for Windows).
3. Install all the necessary dependencies with `pip install -r requirements.txt`.
4. Run `python -m flask --app src.app run --debug`.

**NOTE:** 
- Always run `python -m pip freeze > requirements.txt` or simply `pip freeze > requirements.txt` whenever installing a new package or library.

---

### Trivia
- Despite my tech stacks focusing on **C# ASP.NET** with machine learning (*ML.NET*), I chose flask with python for this specific project due to my target hosting platform which is vercel. Vercel does not support **ASP.NET** projects.