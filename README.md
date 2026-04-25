# Policy Adaptation AI Web App

An AI-powered policy analysis and adaptation system built with Python, Flask, and Gemini API.  
This application allows users to upload policy documents (PDF), generate structured summaries, and create scenario-based adapted policy drafts.


## Key Features
- PDF text extraction (PyMuPDF + PyPDF2 fallback)
- Text cleaning and preprocessing
- AI-powered policy summarization
- Interactive question-based scenario building
- Full policy draft generation
- REST API endpoints for frontend integration

## Tech Stack
- **Backend:** Python, Flask
- **AI Model:** Gemini 2.5 Flash API
- **PDF Processing:** PyMuPDF (fitz), PyPDF2
- **NLP:** NLTK
- **Environment Variables:** python-dotenv
- **CORS Handling:** Flask-CORS

