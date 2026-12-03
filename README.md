# AI Employee Onboarding Assistant

An AI-powered Employee Onboarding Assistant built using **Python, Claude AI, and Retrieval-Augmented Generation (RAG)**.

This application helps new employees understand company policies, find answers to HR-related questions, manage onboarding activities, track task completion, and receive personalized learning recommendations through a simple command-line interface.

## Features

- **AI HR Assistant:** Ask questions about company policies, leave policies, onboarding procedures, and workplace guidelines.
- **RAG-Based Question Answering:** Retrieves relevant information from uploaded company documents before generating responses.
- **Hybrid Search:** Combines semantic search and keyword-based BM25 search to retrieve relevant information.
- **Claude AI Integration:** Uses Anthropic's Claude API to generate contextual answers.
- **Source Citations:** Provides document references used to generate answers.
- **Unknown Answer Handling:** Instructs the AI to acknowledge when the available documentation does not contain sufficient information.
- **Document Upload:** Supports PDF, DOCX, and TXT files.
- **Onboarding Checklist:** View, manage, and update onboarding tasks.
- **Progress Tracking:** Monitor completed and pending onboarding activities.
- **Employee Profile:** Maintain basic employee information, including name, role, and department.
- **AI Learning Recommendations:** Generate personalized learning recommendations based on employee role and department.

## Technology Stack

- **Python** – Core application
- **Claude AI (Anthropic API)** – AI-powered responses
- **ChromaDB** – Vector database
- **Sentence Transformers** – Text embeddings
- **BM25** – Keyword-based search
- **SQLite** – Employee profiles and onboarding task storage
- **PyPDF** – PDF document extraction
- **python-docx** – DOCX document extraction
- **python-dotenv** – Environment variable management

## Project Structure

```text
ai-employee-onboarding-assistant/
│
├── onboarding_assistant.py
├── requirements.txt
├── README.md
└── .gitignore
```

The complete application logic is implemented in a single Python file.

## Prerequisites

- Python 3.10 or later
- Anthropic API key
- Internet connection for Claude API access and initial embedding model download

## Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ai-employee-onboarding-assistant.git

cd ai-employee-onboarding-assistant
```

### 2. Create a virtual environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project directory and add your Anthropic API key:

```env
ANTHROPIC_API_KEY=your_anthropic_api_key
CLAUDE_MODEL=claude-sonnet-4-5
```

Replace `your_anthropic_api_key` with your actual API key.

### 5. Run the application

```bash
python onboarding_assistant.py
```

## Application Menu

```text
========================================
   AI EMPLOYEE ONBOARDING ASSISTANT
========================================

1. Ask AI HR Assistant
2. Upload Company Documents
3. View Onboarding Checklist
4. Update Task Status
5. View Onboarding Progress
6. AI Learning Recommendations
7. Update Employee Profile
8. Add Custom Onboarding Task
9. View Knowledge Base Status
0. Exit
```

## How It Works

The application uses Retrieval-Augmented Generation (RAG) to answer employee questions using uploaded company documents.

### RAG Workflow

```text
         Company Documents
                 |
                 v
          Text Extraction
                 |
                 v
            Text Chunking
                 |
                 v
         Generate Embeddings
                 |
                 v
              ChromaDB
                 |
                 |
         Employee Question
                 |
                 v
            Hybrid Search
             /         \
            v           v
     Semantic Search  BM25 Search
            \           /
             \         /
                 v
         Relevant Documents
                 |
                 v
              Claude AI
                 |
                 v
       Answer with Source References
```

### Data Storage

- **ChromaDB:** Stores document embeddings and metadata.
- **SQLite:** Stores employee profiles and onboarding checklist tasks.
- **Local Storage:** Maintains application database and vector database files.

## Example Questions

Employees can ask questions such as:

- How many days of annual leave are available?
- What documents are required during onboarding?
- What is the company's work-from-home policy?
- What are the steps involved in employee onboarding?
- What learning resources should I focus on for my role?

*Note: Answers depend on the accuracy and completeness of the uploaded company documents.*

## Future Enhancements

- Web-based interface using Streamlit.
- Employee authentication and role-based access.
- Admin dashboard for onboarding management.
- Email notifications for pending tasks.
- Multi-employee onboarding support.
- Improved retrieval evaluation and confidence-based answer validation.

## Security

- Store API keys using environment variables.
- Never commit `.env` files or API credentials.
- Use sample or synthetic HR documents for public demonstrations.
- Avoid uploading confidential company documents or employee information.

## Author

**Vishwa V**

Python | Backend Development | Generative AI | RAG

---

⭐ If you find this project useful, consider giving the repository a star!
