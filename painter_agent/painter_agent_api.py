from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, List
from painter_agent import PainterAgent, PainterParameters

app = FastAPI(title="Jieziyuan Painter API")

class PaintRequest(BaseModel):
    params: Dict
    step_descriptions: List[str]

@app.post("/paint")
def paint(req: PaintRequest):
    agent = PainterAgent()
    params = PainterParameters(**req.params)
    return agent.generate_lesson(params, req.step_descriptions)
