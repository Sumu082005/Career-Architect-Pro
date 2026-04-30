import os
import json
import logging
from typing import List, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq
from PyPDF2 import PdfReader
from duckduckgo_search import DDGS
import io

load_dotenv()

# Configure Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configure LLM (Groq)
api_key = os.getenv("LLM_API_KEY")
if api_key:
    client = Groq(api_key=api_key)
else:
    logger.warning("LLM_API_KEY not found in environment. AI features will fail.")
    client = None

# Model to use
MODEL_NAME = "llama-3.3-70b-versatile"

app = FastAPI(title="Career Architect Pro (Groq Edition)")

class CareerAnalysisRequest(BaseModel):
    current_role: str
    target_role: str
    current_skills: str
    work_preference: str
    goal_type: str = "Career"
    education_tier: Optional[str] = None
    previous_role: Optional[str] = None
    work_mode_preference: Optional[str] = None
    current_location: Optional[str] = None
    user_story: Optional[str] = None

@app.get("/")
async def read_index():
    return FileResponse("index.html")

def extract_json(text: str) -> dict:
    """Utility to extract JSON from LLM response which might have markdown."""
    try:
        # Try finding JSON block
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0].strip()
        elif "```" in text:
            text = text.split("```")[1].split("```")[0].strip()
        return json.loads(text)
    except Exception:
        # Fallback to direct load
        return json.loads(text.strip())

@app.post("/parse_pdf")
async def parse_pdf(file: UploadFile = File(...)):
    if not client:
        raise HTTPException(status_code=500, detail="Groq API not configured.")
    
    try:
        # 1. Extract Text from PDF
        pdf_content = await file.read()
        pdf_reader = PdfReader(io.BytesIO(pdf_content))
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        
        # 2. Use LLM to Parse
        prompt = f"""
        Extract the user's most recent job title, previous job title, and a comma-separated list of top technical/soft skills from the following resume text.
        Return ONLY valid JSON: {{"current_role": "...", "previous_role": "...", "skills": "..."}}.
        
        Resume Text:
        {text[:4000]}
        """
        
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"}
        )
        
        data = json.loads(completion.choices[0].message.content)
        return data
    except Exception as e:
        logger.error(f"Error parsing PDF: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to parse PDF: {str(e)}")

@app.post("/analyze_career")
async def analyze_career(request: CareerAnalysisRequest):
    if not client:
        raise HTTPException(status_code=500, detail="Groq API not configured.")
    
    try:
        # Step 1: The LLM Brain
        prompt = f"""
        Act as a senior career strategist. Analyze the following profile:
        - Goal Type: {request.goal_type}
        - Education Tier: {request.education_tier if request.goal_type == "Education" else "N/A"}
        - Previous Role: {request.previous_role}
        - Current Role: {request.current_role}
        - Target Role/Program: {request.target_role}
        - Skills: {request.current_skills}
        - Current Location: {request.current_location}
        - User Story/Dilemma: {request.user_story}
        - Scholarship Needed: {request.work_preference if request.goal_type == "Education" else "N/A"}
        - Work Mode Preference: {request.work_mode_preference if request.goal_type == "Career" else "N/A"}

        Calculate a score out of 100.
        - If Career: 40% Skill Alignment, 40% Market Velocity, 20% Friction.
        - If Education: Dynamic split based on academic level.
        
        Factor in the user_story (if provided) to heavily influence the dilemma resolution.
        Explicitly recommend a target geographic destination based on the data (e.g., shifting to a tech hub, or staying local).
        Compare the user's current_location with the recommended_location.

        Return ONLY a strict JSON object with this exact structure:
        {{
            "overall_score": int,
            "verdict": "string",
            "justifications": [
                {{
                    "text": "Detailed justification citing market trends or skill gaps",
                    "search_query": "A highly specific Google search query to verify this claim"
                }},
                ... (at least 3 justifications)
            ],
            "recommended_location": {{
                "name": "Berlin, Germany",
                "latitude": 52.5200,
                "longitude": 13.4050,
                "hover_details": "High demand for tech, favorable freelance visa, lower cost of living."
            }},
            "is_relocation_recommended": bool,
            "relocation_explanation": "Detailed reasoning for moving or staying..."
        }}
        """
        
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"}
        )
        
        llm_data = json.loads(completion.choices[0].message.content)
        
        # Step 2: The Search Grounding (Anti-Hallucination)
        grounded_justifications = []
        with DDGS() as ddgs:
            for item in llm_data["justifications"]:
                query = item["search_query"]
                search_results = list(ddgs.text(query, max_results=1))
                
                source = "Market Evidence"
                date = "Recent"
                
                if search_results:
                    res = search_results[0]
                    raw_url = res.get("href", "")
                    
                    # Extract Domain
                    from urllib.parse import urlparse
                    if raw_url:
                        domain = urlparse(raw_url).netloc
                        source = domain.replace("www.", "") if domain else res.get("title", "Verified Source")
                    
                    # Extract Date (Naive)
                    snippet = res.get("body", "")
                    import re
                    date_match = re.search(r'([A-Z][a-z]{2}\s\d{1,2},\s\d{4}|\d{4})', snippet)
                    if date_match:
                        date = date_match.group(1)
                
                grounded_justifications.append({
                    "text": item["text"],
                    "source": source,
                    "date": date
                })
        
        return {
            "overall_score": llm_data["overall_score"],
            "verdict": llm_data["verdict"],
            "justifications": grounded_justifications,
            "recommended_location": llm_data.get("recommended_location"),
            "is_relocation_recommended": llm_data.get("is_relocation_recommended"),
            "relocation_explanation": llm_data.get("relocation_explanation")
        }
        
    except Exception as e:
        logger.error(f"Error analyzing career: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
