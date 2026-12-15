from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

# Данные рынка (площадь м², комнаты, цена в млн ₸)
AREA  = [32, 45, 62, 28, 95, 55, 70, 110, 40, 85]
ROOMS = [1, 1, 2, 1, 3, 2, 2, 4, 1, 3]
PRICE = [18.5, 24.0, 32.5, 15.0, 55.0, 28.5, 38.0, 72.0, 21.5, 48.0]


def fit_linear_regression(x1, x2, y):
    """Линейная регрессия price = b0 + b1*area + b2*rooms (метод наименьших квадратов, без библиотек)."""
    n = len(y)
    m1, m2, my = sum(x1) / n, sum(x2) / n, sum(y) / n
    s11 = sum((a - m1) ** 2 for a in x1)
    s22 = sum((b - m2) ** 2 for b in x2)
    s12 = sum((a - m1) * (b - m2) for a, b in zip(x1, x2))
    s1y = sum((a - m1) * (c - my) for a, c in zip(x1, y))
    s2y = sum((b - m2) * (c - my) for b, c in zip(x2, y))
    det = s11 * s22 - s12 ** 2
    b1 = (s1y * s22 - s2y * s12) / det
    b2 = (s2y * s11 - s1y * s12) / det
    b0 = my - b1 * m1 - b2 * m2
    return b0, b1, b2


B0, B1, B2 = fit_linear_regression(AREA, ROOMS, PRICE)


class ApartmentData(BaseModel):
    area: float
    rooms: int


@app.get("/api")
def health_check():
    return {"status": "ok"}


@app.post("/api/predict")
def predict_price(data: ApartmentData):
    price_mln = B0 + B1 * data.area + B2 * data.rooms
    return {"predicted_price_kzt": round(price_mln * 1_000_000), "message": "Success"}
