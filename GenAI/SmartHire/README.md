# SmartHire AI Agent – AI-Powered Mock Interview System

SmartHire AI Agent is a Python-based Generative AI application that simulates a technical interview using a locally running Large Language Model (LLM). It evaluates users' answers, provides AI-generated feedback, assigns scores, and generates a final interview performance report.

The application uses **Ollama** to interact with a locally hosted Llama model, allowing users to conduct mock interviews without depending on paid cloud-based AI APIs.

## 🚀 Features

- **AI-Powered Interview:** Conducts technical mock interviews using a Large Language Model.
- **Multiple Technical Topics:** Covers Python, OOP, Machine Learning, Deep Learning, Transformers, LLMs, RAG, and AI Agents.
- **Answer Evaluation:** Evaluates answers based on relevance, accuracy, and understanding.
- **Automated Scoring:** Assigns scores out of 10 for individual answers.
- **Personalized Feedback:** Provides AI-generated feedback and suggestions for improvement.
- **Topic-Wise Interviews:** Allows users to select a specific technical topic.
- **Full Interview Mode:** Conducts an interview covering all available questions.
- **Final Performance Report:** Generates an overall score and performance assessment.
- **Report Generation:** Saves interview reports as text files.
- **Local LLM Integration:** Uses Ollama to run the Llama model locally.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| Ollama | Local LLM execution |
| Llama 3.2 | AI-powered answer evaluation |
| Requests | HTTP communication with Ollama |
| Regular Expressions | Score extraction |
| OS Module | File and directory management |
| Datetime | Report timestamp generation |

## 📂 Project Structure

```text
SmartHire-AI-Agent/
│
├── main.py                 # Main application and interview workflow
├── interview_agent.py      # Interview evaluation and scoring logic
├── llm_engine.py           # Ollama and LLM integration
├── questions.py            # Technical interview questions
├── report_generator.py     # Interview report generation
│
├── reports/                # Generated interview reports
│
└── README.md               # Project documentation


## 🔄 Application Workflow

1. User launches the application.
2. Enters their name.
3. Selects either a full interview or a topic-wise interview.
4. Application displays a technical question.
5. User submits an answer.
6. The application sends the question and answer to the LLM through Ollama.
7. The LLM evaluates the answer and generates feedback.
8. The application extracts the score and updates the interview history.
9. After the interview, an overall performance report is generated.
10. The report is saved in the `reports/` directory.



## 📄 Interview Report

After completing an interview, SmartHire AI Agent generates a report containing:

- Candidate name
- Questions asked
- Candidate answers
- AI-generated evaluations
- Individual question scores
- Overall interview score
- Performance category

Reports are saved locally in the `reports/` directory.


---

⭐ If you find this project useful, consider giving the repository a star!
