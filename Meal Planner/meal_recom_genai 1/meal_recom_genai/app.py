import streamlit as st
import sys
import subprocess
import pkg_resources
from packaging import version

# Import handling with fallback options
def safe_import_numpy():
    """Safely import numpy with version compatibility"""
    try:
        import numpy as np
        # Test basic numpy functionality
        test_array = np.array([1, 2, 3])
        return np, None
    except ImportError as e:
        return None, f"NumPy import failed: {e}"
    except Exception as e:
        return None, f"NumPy test failed: {e}"

def safe_import_opencv():
    """Safely import OpenCV with fallback to basic image processing"""
    try:
        import cv2
        # Test basic cv2 functionality
        test_array = cv2.__version__
        return cv2, None
    except ImportError as e:
        return None, f"OpenCV import failed: {e}"
    except Exception as e:
        return None, f"OpenCV test failed: {e}"

# Try importing numpy
np, numpy_error = safe_import_numpy()
if np is None:
    st.error("❌ NumPy Import Error")
    st.error(f"Error: {numpy_error}")
    st.markdown("""
    ### 🔧 Fix NumPy Import Error:
    
    **Step 1: Complete cleanup and reinstall**
    ```bash
    pip uninstall numpy opencv-python opencv-python-headless -y
    pip cache purge
    pip install numpy==1.24.3
    pip install opencv-python-headless==4.8.1.78
    ```
    
    **Step 2: If still failing, try conda (recommended)**
    ```bash
    conda install numpy=1.24.3 -c conda-forge
    conda install opencv -c conda-forge
    ```
    
    **Step 3: Alternative - use system OpenCV**
    ```bash
    # Ubuntu/Debian
    sudo apt-get install python3-opencv python3-numpy
    
    # macOS
    brew install opencv python-numpy
    ```
    
    **Step 4: If using Google Colab or cloud environment**
    ```bash
    !pip install --force-reinstall numpy==1.24.3 opencv-python-headless==4.8.1.78
    ```
    """)
    st.stop()

# Try importing OpenCV
cv2, opencv_error = safe_import_opencv()
if cv2 is None:
    st.warning("⚠️ OpenCV not available - using fallback image processing")
    cv2 = None  # We'll handle this in the facial analysis function

# Test numpy compatibility
try:
    # Fix deprecated numpy types
    if hasattr(np, 'int') and np.int is not int:
        np.int = int
    if hasattr(np, 'float') and np.float is not float:
        np.float = float
    if hasattr(np, 'complex') and np.complex is not complex:
        np.complex = complex
except Exception:
    pass  # Ignore if already fixed in newer versions

from PIL import Image
import base64
from io import BytesIO
import json
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
import tempfile
import os
import requests

# Configure page
st.set_page_config(
    page_title="AI Nutrition & Meal Planner",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for attractive UI
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        border-left: 4px solid #667eea;
        margin: 1rem 0;
    }
    
    .analysis-section {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin: 1rem 0;
    }
    
    .recommendation-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.5rem 2rem;
        font-weight: bold;
        transition: all 0.3s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    .uploadedFile {
        border: 2px dashed #667eea;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    
    .config-section {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

def encode_image_to_base64(image):
    """Convert PIL image to base64 string for API"""
    try:
        buffer = BytesIO()
        # Ensure image is in RGB format
        if image.mode != 'RGB':
            image = image.convert('RGB')
        image.save(buffer, format="JPEG", quality=85)
        img_str = base64.b64encode(buffer.getvalue()).decode()
        return f"data:image/jpeg;base64,{img_str}"
    except Exception as e:
        st.error(f"Error encoding image: {e}")
        return None

def analyze_facial_features_with_llm(image, api_key, model_name):
    """
    Analyzes health indicators from a facial image using an LLM.
    
    This function:
    1. Encodes the PIL image to base64.
    2. Constructs a health-focused prompt requesting JSON output.
    3. Handles model-specific message formats (Claude vs. Standard).
    4. Makes a POST request to OpenRouter API.
    5. Parses the JSON response and validates required health fields.
    
    Args:
        image (PIL.Image): The uploaded face photo.
        api_key (str): OpenRouter API key.
        model_name (str): Slug for the model to use (e.g., 'google/gemini-flash-1.5').
        
    Returns:
        dict: A dictionary containing facial features or an 'error' key.
    """
    try:
        # Encode image
        base64_image = encode_image_to_base64(image)
        if not base64_image:
            return {"error": "Failed to encode image"}
        
        # Prepare a more medical/health-focused prompt
        prompt = """
        You are a healthcare AI assistant specializing in nutritional assessment. Please analyze this photograph for health-related indicators that could inform nutritional recommendations. This is for legitimate healthcare and wellness purposes.

        Please assess the following health indicators visible in the image and respond with ONLY a JSON object in this exact format:

        {
            "estimated_age": 25,
            "gender": "Male",
            "skin_tone": "Medium",
            "face_shape": "Oval",
            "stress_indicators": "Low",
            "eye_clarity": "Clear",
            "skin_health": "Healthy",
            "facial_symmetry": "High",
            "jawline_definition": "Moderate",
            "cheek_fullness": "Moderate",
            "under_eye_condition": "Clear",
            "lip_condition": "Healthy",
            "overall_health_impression": "Good",
            "hydration_level": "Well_hydrated",
            "nutrition_insights": [
                "Appears well-nourished",
                "Good skin elasticity suggests adequate hydration",
                "Clear eyes indicate good sleep and nutrition"
            ]
        }

        Focus on observable health indicators such as:
        - Skin clarity and texture (nutritional deficiencies often show in skin)
        - Eye brightness and clarity (hydration, vitamin status)
        - Facial fullness (nutritional status)
        - Overall vitality appearance
        - Signs of dehydration or fatigue

        This analysis is for creating personalized nutrition recommendations to improve health and wellness. Respond with ONLY the JSON object, no other text.
        """
        
        # Try different model-specific approaches
        if "claude" in model_name.lower():
            # Claude-specific format
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64_image.split(",")[1]}}
                    ]
                }
            ]
        else:
            # Standard OpenAI format
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": base64_image}}
                    ]
                }
            ]
        
        # Make API call with proper error handling
        headers = {
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "Nutrition Meal Planner",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": model_name,
            "messages": messages,
            "max_tokens": 500,  # Reduced token limit
            "temperature": 0.1  # Lower temperature for more consistent JSON
        }
        
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=60
        )
        
        if response.status_code == 200:
            result = response.json()
            content = result['choices'][0]['message']['content'].strip()
            
            # Handle model refusal
            if any(refuse_phrase in content.lower() for refuse_phrase in [
                "i can't", "i'm sorry", "i cannot", "not appropriate", "unable to",
                "don't feel comfortable", "can't help", "refuse to"
            ]):
                return {
                    "error": "Model refused analysis",
                    "message": "The AI model declined to analyze the image. Try a different model or ensure the image shows only a clear face photo.",
                    "suggested_models": ["anthropic/claude-3.5-sonnet", "openai/gpt-4o", "google/gemini-pro-1.5"],
                    "raw_response": content
                }
            
            # Try to extract JSON from response
            try:
                # Find JSON in the response
                start_idx = content.find('{')
                end_idx = content.rfind('}') + 1
                if start_idx != -1 and end_idx != 0:
                    json_str = content[start_idx:end_idx]
                    analysis = json.loads(json_str)
                    
                    # Validate required fields
                    required_fields = ['estimated_age', 'gender', 'skin_health', 'overall_health_impression']
                    if all(field in analysis for field in required_fields):
                        return analysis
                    else:
                        return {
                            "error": "Incomplete analysis data",
                            "message": "The AI response was missing required fields",
                            "raw_response": content
                        }
                else:
                    return {
                        "error": "No JSON found in response",
                        "message": "The AI didn't return data in the expected format",
                        "raw_response": content,
                        "suggestion": "Try a different model or rephrase the request"
                    }
            except json.JSONDecodeError as e:
                return {
                    "error": f"JSON parsing failed: {str(e)}",
                    "raw_response": content,
                    "suggestion": "The AI response format was invalid. Try a different model."
                }
        else:
            error_msg = f"API Error: {response.status_code}"
            try:
                error_detail = response.json()
                if 'error' in error_detail:
                    error_info = error_detail['error']
                    if isinstance(error_info, dict):
                        error_msg = error_info.get('message', str(error_info))
                        
                        # Handle specific error codes
                        if response.status_code == 402:  # Payment required
                            return {
                                "error": "Insufficient Credits",
                                "message": "You don't have enough credits for this request.",
                                "suggestion": "Add more credits at https://openrouter.ai/settings/credits or try a cheaper model like 'google/gemini-pro-1.5'",
                                "credit_url": "https://openrouter.ai/settings/credits"
                            }
                    else:
                        error_msg = str(error_info)
            except:
                error_msg += f" - {response.text}"
            
            return {
                "error": error_msg,
                "suggestion": "Check your API key, model selection, and account credits"
            }
            
    except requests.exceptions.Timeout:
        return {
            "error": "Request timeout",
            "message": "The AI service took too long to respond. Please try again."
        }
    except requests.exceptions.ConnectionError:
        return {
            "error": "Connection error", 
            "message": "Could not connect to the AI service. Check your internet connection."
        }
    except Exception as e:
        return {
            "error": f"Unexpected error: {str(e)}",
            "suggestion": "Please try again or contact support if the issue persists"
        }

def generate_nutrition_plan_with_llm(facial_analysis, medical_history, api_key, model_name, user_name="User"):
    """
    Generates a personalized nutrition and meal plan based on facial analysis and medical history.
    
    This process:
    1. Consolidates facial health indicators and user medical history.
    2. Requests a structured JSON response covering calories, macros, and specific meal ideas.
    3. Provides actionable health insights and lifestyle recommendations.
    
    Args:
        facial_analysis (dict): Results from the facial analysis step.
        medical_history (str): User-provided medical context.
        api_key (str): OpenRouter API key.
        model_name (str): LLM model slug.
        user_name (str): Name of the user for personalization.
        
    Returns:
        dict: Structured nutrition plan or an 'error' dictionary.
    """
    try:
        # More concise prompt to reduce token usage
        prompt = f"""
        Create a personalized nutrition plan based on:

        FACIAL ANALYSIS: {json.dumps(facial_analysis, indent=1)}
        MEDICAL HISTORY: {medical_history}
        USER: {user_name}

        Respond with ONLY this JSON structure:

        {{
            "nutritional_needs": {{
                "daily_calories": <number>,
                "protein_grams": <number>,
                "carb_grams": <number>,
                "fat_grams": <number>,
                "water_liters": <number>,
                "key_vitamins": ["vitamin1", "vitamin2"],
                "key_minerals": ["mineral1", "mineral2"]
            }},
            "meal_suggestions": {{
                "breakfast": ["meal 1", "meal 2", "meal 3"],
                "lunch": ["meal 1", "meal 2", "meal 3"],
                "dinner": ["meal 1", "meal 2", "meal 3"],
                "snacks": ["snack 1", "snack 2"]
            }},
            "health_insights": ["insight 1", "insight 2", "insight 3"],
            "lifestyle_recommendations": ["tip 1", "tip 2", "tip 3"],
            "supplement_suggestions": ["supplement 1", "supplement 2"],
            "foods_to_emphasize": ["food 1 - reason", "food 2 - reason"],
            "foods_to_limit": ["food 1 - reason", "food 2 - reason"],
            "meal_timing_advice": {{
                "breakfast_time": "time range",
                "lunch_time": "time range", 
                "dinner_time": "time range",
                "snack_timing": "advice"
            }},
            "hydration_plan": {{
                "daily_water_target": "amount with timing",
                "hydration_tips": ["tip 1", "tip 2"]
            }},
            "weekly_meal_prep_suggestions": ["prep 1", "prep 2"]
        }}

        Base recommendations on age, gender, medical conditions, and facial health indicators. Be specific and actionable.
        """
        
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "HTTP-Referer": "http://localhost:8501",
                "X-Title": "Nutrition Meal Planner"
            },
            json={
                "model": model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "max_tokens": 1200,  # Reduced from 2000
                "temperature": 0.3
            },
            timeout=60
        )
        
        if response.status_code == 200:
            result = response.json()
            content = result['choices'][0]['message']['content']
            
            try:
                # Find JSON in the response
                start_idx = content.find('{')
                end_idx = content.rfind('}') + 1
                json_str = content[start_idx:end_idx]
                analysis = json.loads(json_str)
                return analysis
            except:
                return {
                    "error": "Could not parse nutrition analysis",
                    "raw_response": content
                }
        else:
            error_msg = f"API Error: {response.status_code}"
            try:
                error_detail = response.json()
                if 'error' in error_detail:
                    error_info = error_detail['error']
                    if isinstance(error_info, dict):
                        error_msg = error_info.get('message', str(error_info))
                        
                        # Handle specific error codes
                        if response.status_code == 402:  # Payment required
                            return {
                                "error": "Insufficient Credits",
                                "message": "You don't have enough credits for nutrition planning.",
                                "suggestion": "Add more credits at https://openrouter.ai/settings/credits or try a cheaper model",
                                "credit_url": "https://openrouter.ai/settings/credits"
                            }
                    else:
                        error_msg = str(error_info)
            except:
                error_msg += f" - {response.text}"
            
            return {
                "error": error_msg,
                "suggestion": "Check your API key, model selection, and account credits"
            }
            
    except Exception as e:
        return {
            "error": f"Exception occurred: {str(e)}"
        }

def create_nutrition_chart(nutritional_needs):
    """Create interactive nutrition breakdown chart"""
    if 'error' in nutritional_needs:
        return None
        
    labels = ['Protein', 'Carbohydrates', 'Fats']
    values = [
        nutritional_needs.get('protein_grams', 0) * 4,
        nutritional_needs.get('carb_grams', 0) * 4,
        nutritional_needs.get('fat_grams', 0) * 9
    ]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=.3,
        marker_colors=colors,
        textinfo='label+percent',
        textfont_size=12
    )])
    
    fig.update_layout(
        title="Daily Macronutrient Distribution",
        font=dict(size=14),
        showlegend=True,
        height=400
    )
    
    return fig

def generate_pdf_report(facial_features, analysis, medical_history, user_name="User"):
    """
    Compiles analysis results into a professional PDF document.
    
    Features:
    - Custom styling with ReportLab.
    - Tabular presentation of facial metrics and nutritional targets.
    - Bulleted lists for meal suggestions and health insights.
    - Automatic cleanup of resources after generation.
    
    Args:
        facial_features (dict): The health indicators detected from photo.
        analysis (dict): The generated nutrition and meal plan.
        medical_history (str): Historical data for context.
        user_name (str): User's name for report header.
        
    Returns:
        str: Path to the generated temporary PDF file.
    """
    
    if 'error' in facial_features or 'error' in analysis:
        return None
        
    # Create temporary file
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.pdf')
    doc = SimpleDocTemplate(temp_file.name, pagesize=A4)
    
    # Styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        spaceAfter=30,
        textColor=colors.HexColor('#667eea'),
        alignment=1
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        spaceAfter=12,
        textColor=colors.HexColor('#764ba2')
    )
    
    # Content
    content = []
    
    # Title
    content.append(Paragraph("AI-Powered Nutrition & Meal Plan Report", title_style))
    content.append(Spacer(1, 20))
    
    # User info
    content.append(Paragraph("Personal Analysis Summary", heading_style))
    
    user_data = [
        ['Generated for:', user_name],
        ['Date:', datetime.now().strftime('%B %d, %Y')],
        ['Estimated Age:', f"{facial_features.get('estimated_age', 'N/A')} years"],
        ['Gender:', facial_features.get('gender', 'N/A')],
        ['Analysis Type:', 'AI Facial Features + Medical History']
    ]
    
    user_table = Table(user_data, colWidths=[2*inch, 3*inch])
    user_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (0,-1), colors.HexColor('#f0f0f0')),
        ('TEXTCOLOR', (0,0), (-1,-1), colors.black),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('FONTNAME', (0,0), (-1,-1), 'Helvetica'),
        ('FONTSIZE', (0,0), (-1,-1), 10),
        ('ROWBACKGROUNDS', (0,0), (-1,-1), [colors.white, colors.HexColor('#f8f8f8')]),
        ('GRID', (0,0), (-1,-1), 1, colors.HexColor('#cccccc'))
    ]))
    
    content.append(user_table)
    content.append(Spacer(1, 20))
    
    # Facial Analysis
    content.append(Paragraph("AI Facial Analysis Results", heading_style))
    
    facial_data = [
        ['Skin Health:', facial_features.get('skin_health', 'N/A')],
        ['Hydration Level:', facial_features.get('hydration_level', 'N/A')],
        ['Stress Indicators:', facial_features.get('stress_indicators', 'N/A')],
        ['Eye Clarity:', facial_features.get('eye_clarity', 'N/A')],
        ['Overall Health:', facial_features.get('overall_health_impression', 'N/A')]
    ]
    
    facial_table = Table(facial_data, colWidths=[2*inch, 3*inch])
    facial_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (0,-1), colors.HexColor('#f0f0f0')),
        ('TEXTCOLOR', (0,0), (-1,-1), colors.black),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('FONTNAME', (0,0), (-1,-1), 'Helvetica'),
        ('FONTSIZE', (0,0), (-1,-1), 10),
        ('ROWBACKGROUNDS', (0,0), (-1,-1), [colors.white, colors.HexColor('#f8f8f8')]),
        ('GRID', (0,0), (-1,-1), 1, colors.HexColor('#cccccc'))
    ]))
    
    content.append(facial_table)
    content.append(Spacer(1, 20))
    
    # Nutritional Recommendations
    nutritional_needs = analysis.get('nutritional_needs', {})
    if nutritional_needs:
        content.append(Paragraph("AI-Generated Nutritional Recommendations", heading_style))
        
        nutrition_data = [
            ['Daily Calories:', f"{nutritional_needs.get('daily_calories', 'N/A')} kcal"],
            ['Protein:', f"{nutritional_needs.get('protein_grams', 'N/A')} g"],
            ['Carbohydrates:', f"{nutritional_needs.get('carb_grams', 'N/A')} g"],
            ['Fats:', f"{nutritional_needs.get('fat_grams', 'N/A')} g"],
            ['Water Intake:', f"{nutritional_needs.get('water_liters', 'N/A')} L"]
        ]
        
        nutrition_table = Table(nutrition_data, colWidths=[2*inch, 3*inch])
        nutrition_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (0,-1), colors.HexColor('#e8f4fd')),
            ('TEXTCOLOR', (0,0), (-1,-1), colors.black),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('FONTNAME', (0,0), (-1,-1), 'Helvetica-Bold'),
            ('FONTSIZE', (0,0), (-1,-1), 10),
            ('ROWBACKGROUNDS', (0,0), (-1,-1), [colors.white, colors.HexColor('#f8f8f8')]),
            ('GRID', (0,0), (-1,-1), 1, colors.HexColor('#667eea'))
        ]))
        
        content.append(nutrition_table)
        content.append(Spacer(1, 20))
    
    # Meal Suggestions
    meal_suggestions = analysis.get('meal_suggestions', {})
    if meal_suggestions:
        content.append(Paragraph("AI-Generated Meal Suggestions", heading_style))
        
        for meal_type, suggestions in meal_suggestions.items():
            content.append(Paragraph(f"{meal_type.title()}:", styles['Heading3']))
            for suggestion in suggestions[:3]:  # Limit to 3 suggestions per meal
                content.append(Paragraph(f"• {suggestion}", styles['Normal']))
            content.append(Spacer(1, 10))
    
    # Health Insights
    health_insights = analysis.get('health_insights', [])
    if health_insights:
        content.append(Paragraph("AI Health Insights", heading_style))
        for insight in health_insights:
            content.append(Paragraph(f"• {insight}", styles['Normal']))
        content.append(Spacer(1, 10))
    
    # Lifestyle Tips
    lifestyle_recommendations = analysis.get('lifestyle_recommendations', [])
    if lifestyle_recommendations:
        content.append(Paragraph("AI Lifestyle Recommendations", heading_style))
        for tip in lifestyle_recommendations:
            content.append(Paragraph(f"• {tip}", styles['Normal']))
    
    content.append(Spacer(1, 30))
    content.append(Paragraph(
        "This report is generated by AI analysis and should be used as a guide. "
        "Please consult with healthcare professionals for medical advice.",
        styles['Italic']
    ))
    
    # Build PDF
    doc.build(content)
    return temp_file.name

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🍽️ AI-Powered Nutrition & Meal Planner</h1>
        <p>Personalized nutrition recommendations using LLM facial analysis and medical history</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Configuration Section
    with st.expander("🔧 API Configuration", expanded=True):
        st.markdown('<div class="config-section">', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        
        with col1:
            api_key = st.text_input(
                "OpenRouter API Key",
                type="password",
                help="Enter your OpenRouter API key from https://openrouter.ai/"
            )
        
        with col2:
            model_options = [
                "google/gemini-flash-1.5",
                "google/gemini-pro-1.5",
                "anthropic/claude-3.5-sonnet",
                "openai/gpt-4o",
                "openai/gpt-4o-mini",
                "meta-llama/llama-3.2-90b-vision-instruct",
                "meta-llama/llama-3.2-11b-vision-instruct"
            ]
            selected_model = st.selectbox(
                "Select Model",
                model_options,
                help="Choose the LLM model for analysis"
            )
        
        # Token usage information
        st.markdown("""
        ### 💰 Token Usage & Credits:
        - **Facial Analysis**: ~300-500 tokens per analysis
        - **Nutrition Planning**: ~800-1200 tokens per plan  
        - **Total per complete analysis**: ~1100-1700 tokens
        - **Estimated cost**: $0.002 - $0.02 per analysis (depending on model)
        
        **💡 Tip**: If you get credit errors, try:
        1. Add more credits at [OpenRouter Settings](https://openrouter.ai/settings/credits)
        2. Use cheaper models like Llama or Gemini
        3. The app uses optimized token limits to minimize costs
        """)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## 📋 User Information")
        user_name = st.text_input("Your Name", placeholder="Enter your name")
        
        st.markdown("## 🖼️ Upload Your Photo")
        uploaded_file = st.file_uploader(
            "Choose an image file", 
            type=['png', 'jpg', 'jpeg'],
            help="Upload a clear photo of your face for AI analysis"
        )
        
        st.markdown("## 📝 Medical History")
        medical_history = st.text_area(
            "Describe your medical history",
            height=150,
            placeholder="Include any medical conditions, allergies, medications, dietary restrictions, or health concerns..."
        )
        
        analyze_button = st.button("🔍 Generate AI Analysis", use_container_width=True)
    
    # Main content area
    if uploaded_file is not None:
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown("### 📸 Uploaded Image")
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Photo", use_column_width=True)
        
        with col2:
            if analyze_button and medical_history.strip() and api_key:
                with st.spinner("🧠 Analyzing facial features with AI..."):
                    # Primary model attempt
                    facial_features = analyze_facial_features_with_llm(image, api_key, selected_model)
                    
                    # Enhanced fallback logic: if primary model fails or is unavailable, try alternatives
                    # Categorize errors that warrant a fallback (availability, refusal, timeout)
                    should_fallback = False
                    if 'error' in facial_features:
                        error_text = str(facial_features.get('error', '')).lower()
                        # Keywords that suggest a different model might work
                        fallback_keywords = ["no endpoints found", "refused", "unavailable", "timeout", "not found", "overloaded"]
                        if any(kw in error_text for kw in fallback_keywords):
                            should_fallback = True
                    
                    if should_fallback:
                        st.warning(f"🔄 Primary model ({selected_model}) encountered an issue: {facial_features.get('error')}. Trying highly reliable fallbacks...")
                        
                        fallback_models = [
                            "google/gemini-flash-1.5",
                            "openai/gpt-4o-mini",
                            "anthropic/claude-3.5-sonnet"
                        ]
                        
                        for fallback_model in fallback_models:
                            if fallback_model != selected_model:
                                with st.status(f"🔄 Attempting analysis with {fallback_model}...", expanded=False):
                                    facial_features = analyze_facial_features_with_llm(image, api_key, fallback_model)
                                    if 'error' not in facial_features:
                                        st.success(f"✅ Analysis successful using fallback: {fallback_model}")
                                        selected_model = fallback_model # Update selected model for the next step
                                        break
                                    else:
                                        st.info(f"⏭️ {fallback_model} also failed, trying next...")
                    
                    if 'error' not in facial_features:
                        with st.spinner("🍽️ Generating personalized nutrition plan..."):
                            # Generate nutrition analysis using LLM
                            analysis = generate_nutrition_plan_with_llm(
                                facial_features, medical_history, api_key, selected_model, user_name or "User"
                            )
                            
                            if 'error' not in analysis:
                                # Store in session state
                                st.session_state.facial_features = facial_features
                                st.session_state.analysis = analysis
                                st.session_state.medical_history = medical_history
                                st.session_state.user_name = user_name or "User"
                                st.success("✅ AI analysis completed successfully!")
                            else:
                                st.error(f"❌ Error in nutrition analysis: {analysis.get('error', 'Unknown error')}")
                                if analysis.get('message'):
                                    st.warning(f"💡 {analysis['message']}")
                                if analysis.get('suggestion'):
                                    st.info(f"🔧 Suggestion: {analysis['suggestion']}")
                                if 'raw_response' in analysis:
                                    with st.expander("View Raw Response"):
                                        st.text_area("Raw Response", analysis['raw_response'], height=150)
                    else:
                        st.error(f"❌ Error in facial analysis: {facial_features.get('error', 'Unknown error')}")
                        
                        # Show specific guidance for model refusal
                        if facial_features.get('error') == 'Model refused analysis':
                            st.warning("🤖 All attempted models declined to analyze the image")
                            
                            st.markdown("""
                            ### 🔧 **Troubleshooting Steps:**
                            
                            **1. Check Your Image:**
                            - ✅ Use a clear, well-lit face photo
                            - ✅ Ensure the person is looking at the camera
                            - ✅ Avoid group photos or multiple faces
                            - ✅ Use standard photo formats (JPG, PNG)
                            
                            **2. Try Different Models:**
                            - **Claude 3.5 Sonnet**: Most permissive for health analysis
                            - **GPT-4o**: Good alternative option
                            - **Gemini Pro**: Often works when others don't
                            
                            **3. Alternative Approach:**
                            - Describe your appearance in the medical history section
                            - Include details like age, skin conditions, energy levels
                            - The nutrition planner will still provide personalized recommendations
                            """)
                            
                            # Offer to proceed with medical history only
                            if st.button("📝 Proceed with Medical History Only", use_container_width=True):
                                # Create basic facial features from user input or defaults
                                basic_features = {
                                    "estimated_age": 30,
                                    "gender": "Not specified",
                                    "skin_health": "Normal",
                                    "overall_health_impression": "Based on medical history",
                                    "hydration_level": "Normal",
                                    "nutrition_insights": ["Analysis based on medical history provided"]
                                }
                                
                                with st.spinner("🍽️ Generating nutrition plan from medical history..."):
                                    analysis = generate_nutrition_plan_with_llm(
                                        basic_features, medical_history, api_key, selected_model, user_name or "User"
                                    )
                                    
                                    if 'error' not in analysis:
                                        st.session_state.facial_features = basic_features
                                        st.session_state.analysis = analysis
                                        st.session_state.medical_history = medical_history
                                        st.session_state.user_name = user_name or "User"
                                        st.success("✅ Medical history-based analysis completed!")
                                        st.experimental_rerun()
                        
                        elif 'suggestion' in facial_features:
                            st.info(f"💡 **Suggestion:** {facial_features['suggestion']}")
                        
                        if facial_features.get('message'):
                            st.warning(f"ℹ️ {facial_features['message']}")
                            
                        if 'raw_response' in facial_features:
                            with st.expander("View Raw Response"):
                                st.text_area("Raw Response", facial_features['raw_response'], height=150)
            
            elif analyze_button and not api_key:
                st.warning("⚠️ Please provide your OpenRouter API key to proceed.")
            elif analyze_button and not medical_history.strip():
                st.warning("⚠️ Please provide your medical history for comprehensive analysis.")
    
    # Display results if analysis is available
    if hasattr(st.session_state, 'facial_features') and hasattr(st.session_state, 'analysis'):
        st.markdown("---")
        
        # Facial Analysis Results
        st.markdown('<div class="analysis-section">', unsafe_allow_html=True)
        st.markdown("## 🔬 AI Facial Analysis Results")
        
        facial_data = st.session_state.facial_features
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Estimated Age", f"{facial_data.get('estimated_age', 'N/A')} years")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Gender", facial_data.get('gender', 'N/A'))
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Skin Health", facial_data.get('skin_health', 'N/A'))
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col4:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Hydration Level", facial_data.get('hydration_level', 'N/A'))
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Additional facial metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Stress Level", facial_data.get('stress_indicators', 'N/A'))
            st.markdown('</div>', unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Eye Clarity", facial_data.get('eye_clarity', 'N/A'))
            st.markdown('</div>', unsafe_allow_html=True)
        with col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Overall Health", facial_data.get('overall_health_impression', 'N/A'))
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Nutritional Recommendations
        analysis_data = st.session_state.analysis
        nutritional_needs = analysis_data.get('nutritional_needs', {})
        
        if nutritional_needs:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown("## 📊 AI-Generated Nutritional Breakdown")
                fig = create_nutrition_chart(nutritional_needs)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("## 🎯 Daily Targets")
                st.markdown(f"""
                <div class="recommendation-box">
                    <h4>Your AI-Recommended Daily Needs</h4>
                    <p><strong>🔥 Calories:</strong> {nutritional_needs.get('daily_calories', 'N/A')} kcal</p>
                    <p><strong>🥩 Protein:</strong> {nutritional_needs.get('protein_grams', 'N/A')} g</p>
                    <p><strong>🍞 Carbs:</strong> {nutritional_needs.get('carb_grams', 'N/A')} g</p>
                    <p><strong>🥑 Fats:</strong> {nutritional_needs.get('fat_grams', 'N/A')} g</p>
                    <p><strong>💧 Water:</strong> {nutritional_needs.get('water_liters', 'N/A')} L</p>
                </div>
                """, unsafe_allow_html=True)
        
        # Key Vitamins and Minerals
        if nutritional_needs.get('key_vitamins') or nutritional_needs.get('key_minerals'):
            st.markdown("## 💊 Key Nutrients Focus")
            col1, col2 = st.columns(2)
            
            with col1:
                if nutritional_needs.get('key_vitamins'):
                    st.markdown("### 🍊 Important Vitamins")
                    for vitamin in nutritional_needs['key_vitamins']:
                        st.markdown(f"• {vitamin}")
            
            with col2:
                if nutritional_needs.get('key_minerals'):
                    st.markdown("### ⚡ Important Minerals")
                    for mineral in nutritional_needs['key_minerals']:
                        st.markdown(f"• {mineral}")
        
        # Meal Suggestions
        meal_suggestions = analysis_data.get('meal_suggestions', {})
        if meal_suggestions:
            st.markdown("## 🍽️ AI-Generated Meal Suggestions")
            
            meal_cols = st.columns(4)
            meal_types = ['breakfast', 'lunch', 'dinner', 'snacks']
            meal_emojis = ['🌅', '☀️', '🌙', '🍎']
            
            for i, (meal_type, emoji) in enumerate(zip(meal_types, meal_emojis)):
                with meal_cols[i]:
                    st.markdown(f"### {emoji} {meal_type.title()}")
                    suggestions = meal_suggestions.get(meal_type, [])
                    for suggestion in suggestions[:3]:  # Show max 3 suggestions
                        st.markdown(f"• {suggestion}")
        
        # Foods to Emphasize and Limit
        col1, col2 = st.columns(2)
        
        with col1:
            foods_to_emphasize = analysis_data.get('foods_to_emphasize', [])
            if foods_to_emphasize:
                st.markdown("## ✅ Foods to Emphasize")
                for food in foods_to_emphasize:
                    st.success(f"✓ {food}")
        
        with col2:
            foods_to_limit = analysis_data.get('foods_to_limit', [])
            if foods_to_limit:
                st.markdown("## ⚠️ Foods to Limit")
                for food in foods_to_limit:
                    st.warning(f"⚠ {food}")
        
        # Health Insights
        health_insights = analysis_data.get('health_insights', [])
        if health_insights:
            st.markdown("## 💡 AI-Generated Health Insights")
            for insight in health_insights:
                st.info(f"🔍 {insight}")
        
        # Lifestyle Recommendations
        lifestyle_recommendations = analysis_data.get('lifestyle_recommendations', [])
        if lifestyle_recommendations:
            st.markdown("## 🌟 AI Lifestyle Recommendations")
            for tip in lifestyle_recommendations:
                st.markdown(f"🎯 {tip}")
        
        # Supplement Suggestions
        supplement_suggestions = analysis_data.get('supplement_suggestions', [])
        if supplement_suggestions:
            st.markdown("## 💊 Supplement Suggestions")
            for supplement in supplement_suggestions:
                st.info(f"💊 {supplement}")
        
        # Meal Timing and Hydration
        col1, col2 = st.columns(2)
        
        with col1:
            meal_timing = analysis_data.get('meal_timing_advice', {})
            if meal_timing:
                st.markdown("## ⏰ Meal Timing Advice")
                st.markdown(f"**🌅 Breakfast:** {meal_timing.get('breakfast_time', 'N/A')}")
                st.markdown(f"**☀️ Lunch:** {meal_timing.get('lunch_time', 'N/A')}")
                st.markdown(f"**🌙 Dinner:** {meal_timing.get('dinner_time', 'N/A')}")
                st.markdown(f"**🍎 Snacks:** {meal_timing.get('snack_timing', 'N/A')}")
        
        with col2:
            hydration_plan = analysis_data.get('hydration_plan', {})
            if hydration_plan:
                st.markdown("## 💧 Hydration Plan")
                st.markdown(f"**Daily Target:** {hydration_plan.get('daily_water_target', 'N/A')}")
                hydration_tips = hydration_plan.get('hydration_tips', [])
                for tip in hydration_tips:
                    st.markdown(f"• {tip}")
        
        # Weekly Meal Prep
        meal_prep = analysis_data.get('weekly_meal_prep_suggestions', [])
        if meal_prep:
            st.markdown("## 🥘 Weekly Meal Prep Suggestions")
            for prep_tip in meal_prep:
                st.markdown(f"📋 {prep_tip}")
        
        # Nutrition Insights from Facial Analysis
        nutrition_insights = facial_data.get('nutrition_insights', [])
        if nutrition_insights:
            st.markdown("## 🔬 Facial Analysis Nutrition Insights")
            for insight in nutrition_insights:
                st.markdown(f"🔍 {insight}")
        
        # PDF Report Generation
        st.markdown("---")
        col1, col2, col3 = st.columns([1, 1, 1])
        
        with col2:
            if st.button("📄 Generate AI PDF Report", use_container_width=True):
                with st.spinner("Generating your personalized AI-powered PDF report..."):
                    pdf_path = generate_pdf_report(
                        st.session_state.facial_features,
                        st.session_state.analysis,
                        st.session_state.medical_history,
                        st.session_state.user_name
                    )
                    
                    if pdf_path:
                        with open(pdf_path, "rb") as pdf_file:
                            pdf_bytes = pdf_file.read()
                        
                        st.download_button(
                            label="📥 Download AI-Generated PDF Report",
                            data=pdf_bytes,
                            file_name=f"ai_nutrition_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                            mime="application/pdf",
                            use_container_width=True
                        )
                        
                        # Clean up temporary file
                        os.unlink(pdf_path)
                        st.success("✅ PDF report generated successfully!")
                    else:
                        st.error("❌ Error generating PDF report.")
    
    else:
        # Welcome message when no analysis has been done
        st.markdown("""
        <div style="text-align: center; padding: 3rem; background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); border-radius: 15px; margin: 2rem 0;">
            <h2>🤖 AI-Powered Nutrition Analysis</h2>
            <div style="display: flex; justify-content: space-around; margin-top: 2rem;">
                <div style="flex: 1; padding: 1rem;">
                    <h3>1️⃣ Configure API</h3>
                    <p>Set up your OpenRouter API key and select an AI model</p>
                </div>
                <div style="flex: 1; padding: 1rem;">
                    <h3>2️⃣ Upload & Analyze</h3>
                    <p>Upload your photo and provide medical history for AI analysis</p>
                </div>
                <div style="flex: 1; padding: 1rem;">
                    <h3>3️⃣ Get AI Insights</h3>
                    <p>Receive personalized nutrition recommendations from advanced AI</p>
                </div>
            </div>
            <div style="margin-top: 2rem; padding: 1rem; background: rgba(255,255,255,0.8); border-radius: 10px;">
                <h3>🧠 Supported AI Models</h3>
                <p>Claude 3.5 Sonnet • GPT-4 Vision • Gemini Pro • Llama 3.2 Vision • and more!</p>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # API Setup Instructions
        with st.expander("📚 Setup Instructions & Troubleshooting", expanded=False):
            tab1, tab2, tab3 = st.tabs(["🔑 API Setup", "📦 Installation", "🔧 Troubleshooting"])
            
            with tab1:
                st.markdown("""
                ### Steps to get your OpenRouter API Key:
                
                1. **Visit OpenRouter**: Go to [https://openrouter.ai/](https://openrouter.ai/)
                2. **Sign Up**: Create an account or log in
                3. **Get API Key**: Navigate to the API section and generate your key
                4. **Add Credits**: Add some credits to your account for API usage
                5. **Use Key**: Paste your API key in the configuration section above
                
                ### Model Recommendations:
                - **Claude 3.5 Sonnet**: Best for detailed analysis and accurate insights
                - **GPT-4 Vision**: Excellent vision capabilities and comprehensive responses  
                - **Gemini Pro 1.5**: Good balance of speed and accuracy
                - **Llama 3.2 Vision**: Cost-effective option with good performance
                
                ### Cost Information:
                - Most models cost between $0.001 - $0.01 per analysis
                - Facial analysis typically uses 500-1000 tokens
                - Nutrition planning uses 1000-2000 tokens
                - Total cost per complete analysis: $0.01 - $0.05
                """)
            
            with tab2:
                st.markdown("""
                ### 🔧 Complete Installation Guide:
                
                **Option 1: Clean Installation (Recommended)**
                ```bash
                # Step 1: Complete cleanup
                pip uninstall numpy opencv-python opencv-python-headless -y
                pip cache purge
                
                # Step 2: Install specific compatible versions
                pip install numpy==1.24.3
                pip install opencv-python-headless==4.8.1.78
                pip install streamlit Pillow plotly reportlab requests packaging
                ```
                
                **Option 2: Using Conda (Most Reliable)**
                ```bash
                conda create -n nutrition_app python=3.9
                conda activate nutrition_app
                conda install numpy=1.24.3 -c conda-forge
                conda install opencv -c conda-forge
                pip install streamlit plotly reportlab requests packaging
                ```
                
                **Option 3: Docker Setup (Guaranteed to work)**
                ```dockerfile
                FROM python:3.9-slim
                RUN apt-get update && apt-get install -y \\
                    python3-opencv python3-numpy
                COPY requirements.txt .
                RUN pip install -r requirements.txt
                ```
                
                **Requirements.txt:**
                ```
                streamlit>=1.28.0
                numpy==1.24.3
                opencv-python-headless==4.8.1.78
                Pillow>=9.0.0
                plotly>=5.15.0
                reportlab>=3.6.0
                requests>=2.28.0
                packaging>=21.0
                ```
                """)
            
            with tab3:
                st.markdown("""
                ### 🚨 Emergency Fixes for Import Errors:
                
                **🔥 MOST EFFECTIVE SOLUTION:**
                ```bash
                # Complete nuclear option - removes all conflicts
                pip freeze | grep -E "numpy|opencv" | xargs pip uninstall -y
                pip install --no-cache-dir numpy==1.24.3
                pip install --no-cache-dir opencv-python-headless==4.8.1.78
                ```
                
                **If you're on Google Colab:**
                ```bash
                !pip uninstall numpy opencv-python opencv-python-headless -y -q
                !pip install --no-deps numpy==1.24.3
                !pip install opencv-python-headless==4.8.1.78
                import importlib
                importlib.invalidate_caches()
                ```
                
                **System-specific solutions:**
                
                **Ubuntu/Debian:**
                ```bash
                sudo apt-get remove python3-numpy python3-opencv
                sudo apt-get install python3-numpy python3-opencv
                pip install --upgrade numpy opencv-python-headless
                ```
                
                **macOS with Homebrew:**
                ```bash
                brew uninstall opencv python-numpy
                brew install opencv python-numpy
                pip install --force-reinstall numpy opencv-python-headless
                ```
                
                **Windows:**
                ```bash
                pip uninstall numpy opencv-python opencv-python-headless
                pip install --no-cache-dir numpy==1.24.3
                pip install --no-cache-dir opencv-python-headless==4.8.1.78
                ```
                
                **If STILL not working:**
                1. **Use this app without OpenCV** - The app will work in fallback mode
                2. **Try different Python version**: Python 3.9 has best compatibility
                3. **Use virtual environment**: `python -m venv nutrition_env`
                4. **Contact support** with your Python version and OS details
                
                **Version Check Commands:**
                ```bash
                python --version
                pip show numpy
                pip show opencv-python-headless
                ```
                """)



if __name__ == "__main__":
    main()