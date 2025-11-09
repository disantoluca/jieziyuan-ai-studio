"""
Jieziyuan Huazhuan Multi-Agent System - Web Interface
Chinese Painting Generation Pipeline with AI
"""

import streamlit as st
import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

# Import agents
from chinese_text_agent import ChineseTextAgent
from prompt_composer_agent import PromptComposerAgent, PaintingStyle, InkTone
from painter_agent import PainterAgent, PainterParameters
from visual_coach_agent import VisualCoachAgent
from tongyi_wanx_client import TongyiWanxClient

# Page configuration
st.set_page_config(
    page_title="Jieziyuan AI Painting Studio",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS with Traditional Chinese Painting Colors
st.markdown("""
<style>
    /* Main App Background - Aged Rice Paper */
    .stApp {
        background: linear-gradient(135deg, #F5E6D3 0%, #E8DCC8 100%);
    }
    
    /* Hero Banner - Soft Yellow with Ink Accents */
    .hero-banner {
        background: linear-gradient(135deg, #F4E4C1 0%, #E8D5B5 25%, #DCC5A0 50%, #D4B896 75%, #C9B18A 100%);
        padding: 3rem 2rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        box-shadow: 0 20px 60px rgba(0,0,0,0.15);
        text-align: center;
        position: relative;
        overflow: hidden;
        animation: gradient-shift 10s ease infinite;
        background-size: 200% 200%;
        border: 2px solid #8B7355;
    }
    
    @keyframes gradient-shift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    .hero-banner::before {
        content: '🎨';
        position: absolute;
        font-size: 15rem;
        opacity: 0.08;
        top: -50px;
        right: -50px;
        transform: rotate(-15deg);
    }
    
    .hero-title {
        font-size: 3.5rem;
        font-weight: 900;
        color: #2C1810;
        text-shadow: 2px 2px 4px rgba(139, 115, 85, 0.3);
        margin: 0;
        letter-spacing: 2px;
        position: relative;
        z-index: 1;
    }
    
    .hero-subtitle {
        font-size: 1.5rem;
        color: #5C4A3A;
        margin-top: 1rem;
        font-weight: 300;
        text-shadow: 1px 1px 2px rgba(139, 115, 85, 0.2);
        position: relative;
        z-index: 1;
    }
    
    .hero-description {
        font-size: 1.1rem;
        color: #6B5544;
        margin-top: 1rem;
        font-weight: 400;
        position: relative;
        z-index: 1;
    }
    
    /* Content Cards - Rice Paper White */
    .stTabs [data-baseweb="tab-panel"] {
        background: #FDFBF7;
        border-radius: 15px;
        padding: 2rem;
        box-shadow: 0 10px 40px rgba(92, 74, 58, 0.15);
        border: 1px solid #E8DCC8;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background: #F9F5EE;
        padding: 1rem;
        border-radius: 15px;
        box-shadow: 0 5px 20px rgba(92, 74, 58, 0.1);
        border: 1px solid #E8DCC8;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: linear-gradient(135deg, #D4B896 0%, #C9B18A 100%);
        color: #2C1810;
        border-radius: 10px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        border: 1px solid #8B7355;
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(201, 177, 138, 0.4);
        background: linear-gradient(135deg, #E8D5B5 0%, #DCC5A0 100%);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #C85A54 0%, #B44C46 100%);
        color: #FDFBF7;
        box-shadow: 0 5px 20px rgba(200, 90, 84, 0.4);
        border: 1px solid #9C3F3A;
    }
    
    /* Sidebar - Ink and Aged Paper */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #3D3020 0%, #5C4A3A 100%);
        color: #F5E6D3;
    }
    
    [data-testid="stSidebar"] .stMarkdown {
        color: #F5E6D3;
    }
    
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #F4E4C1 !important;
    }
    
    /* Input Fields - Rice Paper */
    .stTextInput input, .stTextArea textarea {
        border: 2px solid #D4B896;
        border-radius: 10px;
        font-size: 1rem;
        background: #FDFBF7;
        transition: all 0.3s ease;
    }
    
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: #C85A54;
        box-shadow: 0 0 0 0.2rem rgba(200, 90, 84, 0.25);
        background: white;
    }
    
    /* Buttons - Vermillion Red */
    .stButton button {
        background: linear-gradient(135deg, #C85A54 0%, #B44C46 100%);
        color: #FDFBF7;
        border: 1px solid #9C3F3A;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 5px 15px rgba(200, 90, 84, 0.3);
    }
    
    .stButton button:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(200, 90, 84, 0.5);
        background: linear-gradient(135deg, #D46A63 0%, #C85A54 100%);
    }
    
    /* Success/Info/Warning/Error Messages */
    .stSuccess {
        background: linear-gradient(135deg, #7A9D54 0%, #6B8E4E 100%);
        color: white;
        border-radius: 12px;
        padding: 1rem;
        border: 1px solid #5C7A3F;
        box-shadow: 0 5px 15px rgba(122, 157, 84, 0.3);
    }
    
    .stInfo {
        background: linear-gradient(135deg, #6B9BD1 0%, #5A8AC2 100%);
        color: white;
        border-radius: 12px;
        padding: 1rem;
        border: 1px solid #4A7AA3;
        box-shadow: 0 5px 15px rgba(107, 155, 209, 0.3);
    }
    
    .stWarning {
        background: linear-gradient(135deg, #E8B55D 0%, #D9A64D 100%);
        color: #2C1810;
        border-radius: 12px;
        padding: 1rem;
        border: 1px solid #C9973E;
        box-shadow: 0 5px 15px rgba(232, 181, 93, 0.3);
    }
    
    .stError {
        background: linear-gradient(135deg, #C85A54 0%, #B44C46 100%);
        color: white;
        border-radius: 12px;
        padding: 1rem;
        border: 1px solid #9C3F3A;
        box-shadow: 0 5px 15px rgba(200, 90, 84, 0.3);
    }
    
    /* Step Boxes */
    .step-box {
        background: linear-gradient(135deg, #FDFBF7 0%, #F9F5EE 100%);
        padding: 1.5rem;
        border-radius: 15px;
        border-left: 5px solid #C85A54;
        margin: 1rem 0;
        box-shadow: 0 5px 15px rgba(92, 74, 58, 0.1);
        transition: all 0.3s ease;
    }
    
    .step-box:hover {
        transform: translateX(5px);
        box-shadow: 0 8px 25px rgba(92, 74, 58, 0.15);
    }
    
    /* Metric Cards */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
        color: #C85A54;
    }
    
    /* Progress Bar - Traditional Colors */
    .stProgress > div > div {
        background: linear-gradient(90deg, #C85A54 0%, #E8B55D 50%, #7A9D54 100%);
        border-radius: 10px;
    }
    
    /* Images */
    img {
        border-radius: 15px;
        box-shadow: 0 10px 30px rgba(92, 74, 58, 0.2);
        transition: all 0.3s ease;
        border: 2px solid #E8DCC8;
    }
    
    img:hover {
        transform: scale(1.02);
        box-shadow: 0 15px 40px rgba(92, 74, 58, 0.3);
    }
    
    /* Expanders */
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, #D4B896 0%, #C9B18A 100%);
        color: #2C1810;
        border-radius: 10px;
        font-weight: 600;
        border: 1px solid #8B7355;
    }
    
    /* Footer - Ink Wash */
    .footer {
        background: linear-gradient(135deg, #3D3020 0%, #5C4A3A 100%);
        color: #F5E6D3;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin-top: 3rem;
        box-shadow: 0 -5px 20px rgba(92, 74, 58, 0.2);
        border: 1px solid #8B7355;
    }
    
    /* Animated Elements */
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
    }
    
    .floating {
        animation: float 3s ease-in-out infinite;
    }
    
    /* Scrollbar - Ink */
    ::-webkit-scrollbar {
        width: 12px;
    }
    
    ::-webkit-scrollbar-track {
        background: #F5E6D3;
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #8B7355 0%, #6B5544 100%);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #C85A54 0%, #B44C46 100%);
    }
    
    /* Select boxes and dropdowns */
    .stSelectbox [data-baseweb="select"] {
        background: #FDFBF7;
        border: 2px solid #D4B896;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #2C1810;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'workflow_results' not in st.session_state:
    st.session_state.workflow_results = None
if 'generated_images' not in st.session_state:
    st.session_state.generated_images = []
if 'asset_card' not in st.session_state:
    st.session_state.asset_card = None

# Hero Banner
st.markdown("""
<div class="hero-banner">
    <h1 class="hero-title floating">🎨 芥子园画传 AI Studio</h1>
    <p class="hero-subtitle">Chinese Painting Generation with Multi-Agent AI</p>
    <p class="hero-description">Transform text into traditional Chinese art • Powered by Tongyi Wanxiang (通义万相)</p>
</div>
""", unsafe_allow_html=True)

# Sidebar configuration
st.sidebar.markdown("""
<div style="text-align: center; padding: 1rem 0; margin-bottom: 1rem;">
    <h1 style="color: #F4E4C1; font-size: 2rem; margin: 0;">⚙️</h1>
    <h2 style="color: #F5E6D3; margin: 0.5rem 0 0 0;">Configuration</h2>
</div>
""", unsafe_allow_html=True)

# API Key configuration
api_key = st.sidebar.text_input(
    "DashScope API Key",
    type="password",
    value=os.getenv("DASHSCOPE_API_KEY", ""),
    help="Get your API key from https://dashscope.console.aliyun.com/"
)

if api_key:
    os.environ["DASHSCOPE_API_KEY"] = api_key

# Region selection
region = st.sidebar.selectbox(
    "Region",
    ["cn", "intl"],
    index=0,
    help="Select 'cn' for China, 'intl' for International"
)
os.environ["DASHSCOPE_REGION"] = region

# Model selection
model = st.sidebar.selectbox(
    "Image Model",
    ["wanx-v1", "wanx2.1-t2i-turbo"],
    index=0
)
os.environ["DASHSCOPE_IMAGE_MODEL"] = model

st.sidebar.markdown("---")

# Advanced settings
with st.sidebar.expander("🔧 Advanced Settings"):
    style = st.selectbox(
        "Painting Style",
        [s.value for s in PaintingStyle],
        index=0
    )
    
    ink_tone = st.selectbox(
        "Ink Tone",
        [t.value for t in InkTone],
        index=1
    )
    
    image_size = st.selectbox(
        "Image Size",
        ["512*512", "1024*1024", "1280*720"],
        index=1
    )
    
    seed = st.number_input(
        "Random Seed",
        min_value=0,
        max_value=4294967291,
        value=12345,
        help="Use same seed for reproducible results"
    )

st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style="background: rgba(255,255,255,0.1); padding: 1rem; border-radius: 10px; margin: 1rem 0;">
    <h3 style="color: #F4E4C1; margin-bottom: 0.5rem;">📊 Workflow Status</h3>
</div>
""", unsafe_allow_html=True)
status_placeholder = st.sidebar.empty()

# Main content area with styled tabs
tab1, tab2, tab3 = st.tabs(["📝 Input Content", "🎨 Generate Art", "📊 View Results"])

with tab1:
    st.header("Input Your Teaching Content")
    
    input_method = st.radio(
        "Choose input method:",
        ["Chinese Text", "Upload Unit JSON"],
        horizontal=True
    )
    
    unit_data = None
    
    if input_method == "Chinese Text":
        st.markdown("### Enter Chinese Text")
        st.caption("The system will analyze the text and extract teaching units automatically.")
        
        chinese_text = st.text_area(
            "Chinese Text",
            height=200,
            placeholder="输入中国书法或绘画教学内容...\n例如：书法是中国传统艺术。起笔藏锋，运笔平稳。转折处要顿笔，收笔要回锋。",
            help="Enter Chinese text about calligraphy or painting techniques"
        )
        
        subject = st.text_input(
            "Subject/Title (Optional)",
            placeholder="例如：莲蕾（三段式）",
            help="Override the extracted title with your own"
        )
        
        if st.button("📖 Analyze Text", type="primary", disabled=not chinese_text):
            with st.spinner("Analyzing Chinese text..."):
                try:
                    # Use ChineseTextAgent to extract units
                    agent = ChineseTextAgent()
                    unit_data = agent.extract_units(chinese_text)
                    
                    if subject:
                        unit_data['zh_title'] = subject
                    
                    st.session_state.unit_data = unit_data
                    st.success("✅ Text analyzed successfully!")
                    
                    # Display extracted unit
                    st.json(unit_data)
                    
                except Exception as e:
                    st.error(f"❌ Error analyzing text: {str(e)}")
    
    else:  # Upload Unit JSON
        st.markdown("### Upload Teaching Unit JSON")
        st.caption("Upload a pre-defined teaching unit in JSON format.")
        
        uploaded_file = st.file_uploader(
            "Choose a JSON file",
            type=['json'],
            help="Upload a unit.json file with teaching content"
        )
        
        if uploaded_file:
            try:
                unit_data = json.load(uploaded_file)
                st.session_state.unit_data = unit_data
                st.success("✅ Unit loaded successfully!")
                st.json(unit_data)
            except Exception as e:
                st.error(f"❌ Error loading JSON: {str(e)}")
        
        # Example unit
        with st.expander("📄 View Example Unit Format"):
            st.json({
                "unit_id": "lotus_bud_tri_segment",
                "zh_title": "莲蕾（三段式）",
                "goal": "以中锋轻线勾莲蕾，三段转折生动自然。",
                "key_points": [
                    "起笔藏锋，提按分明，线条轻盈。",
                    "第二段转折略内扣，衔接顺畅。",
                    "收笔回锋，蕾尖内敛，留白见气口。"
                ],
                "mistakes": ["线条过重或断裂。", "转折角度过急。"],
                "fixes": ["提按适度，笔锋柔中带刚。", "转折处稍顿，使笔意圆转。"],
                "refs": []
            })

with tab2:
    st.header("Generate AI Paintings")
    
    if not api_key:
        st.warning("⚠️ Please enter your DashScope API key in the sidebar first.")
    elif 'unit_data' not in st.session_state:
        st.info("👈 Please provide input in the 'Input' tab first.")
    else:
        unit = st.session_state.unit_data
        
        # Display unit summary
        st.markdown("### 📋 Teaching Unit Summary")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"**Title:** {unit.get('zh_title', 'N/A')}")
            st.markdown(f"**Goal:** {unit.get('goal', 'N/A')}")
        
        with col2:
            st.markdown(f"**Key Points:** {len(unit.get('key_points', []))}")
            st.markdown(f"**Unit ID:** {unit.get('unit_id', 'N/A')}")
        
        st.markdown("---")
        
        # Generate button
        if st.button("🎨 Generate Paintings", type="primary", key="generate"):
            
            # Progress tracking
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                # Step 1: Compose Prompt
                status_text.text("Step 1/4: Composing painting prompts...")
                progress_bar.progress(25)
                status_placeholder.info("🎯 Composing prompts...")
                
                composer = PromptComposerAgent()
                prompt_block = composer.compose_prompt(
                    unit,
                    style=PaintingStyle(style),
                    ink_tone=InkTone(ink_tone)
                )
                
                # Override with user settings
                prompt_block['params']['seed'] = seed
                prompt_block['params']['size'] = image_size
                
                st.success("✅ Prompts composed successfully!")
                with st.expander("View Generated Prompts"):
                    st.json(prompt_block)
                
                # Step 2: Generate Images
                status_text.text("Step 2/4: Generating AI paintings...")
                progress_bar.progress(50)
                status_placeholder.info("🎨 Generating images...")
                
                client = TongyiWanxClient()
                panels = []
                
                # Create columns for image display
                image_cols = st.columns(len(prompt_block['step_descriptions']))
                
                for i, (desc, col) in enumerate(zip(prompt_block['step_descriptions'], image_cols)):
                    with col:
                        st.markdown(f"**Panel {i+1}**")
                        with st.spinner(f"Generating..."):
                            # Compose full prompt
                            full_prompt = f"{prompt_block['params']['subject']}，国画风格，宣纸，细线条，中锋用笔。{desc}"
                            
                            try:
                                result = client.generate_image(
                                    prompt=full_prompt,
                                    negative_prompt=", ".join(prompt_block['params'].get('negative', [])),
                                    seed=seed + i  # Different seed for each panel
                                )
                                
                                if result.get('status') == 'succeeded' and result.get('images'):
                                    image_url = result['images'][0]
                                    panels.append({
                                        "step": i + 1,
                                        "path": image_url,
                                        "description": desc,
                                        "prompt": full_prompt
                                    })
                                    
                                    # Display image
                                    st.image(image_url, caption=f"Step {i+1}", use_column_width=True)
                                    st.caption(desc)
                                else:
                                    st.error(f"❌ Failed: {result.get('error', 'Unknown error')}")
                                    
                            except Exception as e:
                                st.error(f"❌ Error: {str(e)}")
                
                st.success(f"✅ Generated {len(panels)} paintings successfully!")
                
                # Step 3: Visual Coaching
                status_text.text("Step 3/4: Evaluating paintings...")
                progress_bar.progress(75)
                status_placeholder.info("👨‍🎨 Evaluating quality...")
                
                coach = VisualCoachAgent()
                image_paths = [p['path'] for p in panels]
                critique = coach.evaluate(image_paths)
                
                st.success("✅ Evaluation completed!")
                
                # Display critique
                st.markdown("### 📊 Quality Evaluation")
                
                # Scores
                scores = critique.get('score', {})
                score_cols = st.columns(4)
                
                metrics = [
                    ("Strokes", "strokes", "✍️"),
                    ("Ink", "ink", "🖤"),
                    ("Composition", "composition", "🎭"),
                    ("Overall", "overall", "⭐")
                ]
                
                for col, (label, key, icon) in zip(score_cols, metrics):
                    with col:
                        score = scores.get(key, 0)
                        st.metric(
                            f"{icon} {label}",
                            f"{score:.1%}",
                            delta=None
                        )
                
                # Advice
                st.markdown("### 💡 Coaching Advice")
                for advice in critique.get('advice', []):
                    st.info(f"**{advice.get('zh', '')}**\n\n{advice.get('en', '')}")
                
                # Step 4: Create Asset Card
                status_text.text("Step 4/4: Creating asset card...")
                progress_bar.progress(100)
                status_placeholder.success("✅ Complete!")
                
                asset_id = f"{prompt_block['params']['subject']}_{int(time.time())}"
                asset_card = {
                    "asset_id": asset_id,
                    "subject": prompt_block['params']['subject'],
                    "timestamp": datetime.now().isoformat(),
                    "files": {
                        "panels": image_paths,
                        "final": image_paths[-1] if image_paths else ""
                    },
                    "prompt": prompt_block,
                    "unit": unit,
                    "evaluation": critique,
                    "settings": {
                        "style": style,
                        "ink_tone": ink_tone,
                        "size": image_size,
                        "seed": seed,
                        "model": model,
                        "region": region
                    }
                }
                
                # Save to session state
                st.session_state.workflow_results = {
                    "panels": panels,
                    "critique": critique,
                    "asset_card": asset_card
                }
                st.session_state.generated_images = panels
                st.session_state.asset_card = asset_card
                
                status_text.text("✅ All steps completed successfully!")
                st.balloons()
                
            except Exception as e:
                st.error(f"❌ Error during generation: {str(e)}")
                import traceback
                with st.expander("Error Details"):
                    st.code(traceback.format_exc())
                status_placeholder.error("❌ Generation failed")

with tab3:
    st.header("Results & Export")
    
    if st.session_state.workflow_results is None:
        st.info("👈 Generate paintings in the 'Generate' tab first.")
    else:
        results = st.session_state.workflow_results
        
        # Display images in gallery
        st.markdown("### 🖼️ Generated Paintings")
        
        panels = results['panels']
        
        # Gallery view
        cols = st.columns(min(3, len(panels)))
        for i, panel in enumerate(panels):
            with cols[i % len(cols)]:
                st.image(panel['path'], caption=f"Step {panel['step']}", use_column_width=True)
                with st.expander("Details"):
                    st.markdown(f"**Description:** {panel['description']}")
                    st.markdown(f"**Prompt:** {panel['prompt'][:100]}...")
                    st.markdown(f"**URL:** [{panel['path']}]({panel['path']})")
        
        st.markdown("---")
        
        # Evaluation Summary
        st.markdown("### 📊 Evaluation Summary")
        critique = results['critique']
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown("#### Scores")
            for key, value in critique.get('score', {}).items():
                st.progress(value, text=f"{key.title()}: {value:.1%}")
        
        with col2:
            st.markdown("#### Recommendations")
            for advice in critique.get('advice', []):
                st.markdown(f"- **{advice.get('zh')}** ({advice.get('en')})")
        
        st.markdown("---")
        
        # Export Section
        st.markdown("### 💾 Export")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Download asset card
            asset_json = json.dumps(st.session_state.asset_card, ensure_ascii=False, indent=2)
            st.download_button(
                "📄 Download Asset Card (JSON)",
                data=asset_json,
                file_name=f"asset_card_{st.session_state.asset_card['asset_id']}.json",
                mime="application/json"
            )
        
        with col2:
            # Download unit
            unit_json = json.dumps(st.session_state.unit_data, ensure_ascii=False, indent=2)
            st.download_button(
                "📋 Download Teaching Unit",
                data=unit_json,
                file_name=f"unit_{st.session_state.asset_card['asset_id']}.json",
                mime="application/json"
            )
        
        with col3:
            # Download prompts
            prompts_json = json.dumps(
                st.session_state.asset_card['prompt'],
                ensure_ascii=False,
                indent=2
            )
            st.download_button(
                "🎯 Download Prompts",
                data=prompts_json,
                file_name=f"prompts_{st.session_state.asset_card['asset_id']}.json",
                mime="application/json"
            )
        
        # Asset Card Preview
        with st.expander("📦 View Complete Asset Card"):
            st.json(st.session_state.asset_card)
        
        # Image URLs
        with st.expander("🔗 Image URLs"):
            for i, panel in enumerate(panels, 1):
                st.text_input(f"Panel {i} URL", panel['path'], key=f"url_{i}")

# Footer
st.markdown("---")
st.markdown(
    """
    <div class="footer">
        <h3 style="margin-bottom: 1rem;">🎨 芥子园画传 Jieziyuan Huazhuan</h3>
        <p style="font-size: 1.1rem; margin-bottom: 0.5rem;">Multi-Agent AI Painting Generation System</p>
        <p style="opacity: 0.9;">Powered by Tongyi Wanxiang (通义万相) • Model Context Protocol</p>
        <p style="margin-top: 1rem; opacity: 0.8; font-size: 0.9rem;">
            ✨ Transform Chinese Text → Extract Units → Compose Prompts → Generate Art → Evaluate Quality ✨
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
