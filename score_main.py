{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 1,
   "id": "ad026b5c-c450-4ddb-b996-8426bb9bece9",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Defaulting to user installation because normal site-packages is not writeable\n",
      "Looking in links: /usr/share/pip-wheels\n",
      "Requirement already satisfied: fastapi in ./.local/lib/python3.12/site-packages (0.165.0)\n",
      "Requirement already satisfied: uvicorn in /opt/conda/envs/anaconda-ai-2025.12-py312/lib/python3.12/site-packages (0.52.4)\n",
      "Requirement already satisfied: starlette>=1.6.0 in ./.local/lib/python3.12/site-packages (from fastapi) (1.10.0)\n",
      "Requirement already satisfied: anyio>=4.1.0 in /opt/conda/envs/anaconda-ai-2025.12-py312/lib/python3.12/site-packages (from fastapi) (4.12.1)\n",
      "Requirement already satisfied: pydantic>=2.9.0 in /opt/conda/envs/anaconda-ai-2025.12-py312/lib/python3.12/site-packages (from fastapi) (2.13.4)\n",
      "Requirement already satisfied: typing-extensions>=4.8.0 in /opt/conda/envs/anaconda-ai-2025.12-py312/lib/python3.12/site-packages (from fastapi) (4.16.0)\n",
      "Requirement already satisfied: typing-inspection>=0.4.2 in /opt/conda/envs/anaconda-ai-2025.12-py312/lib/python3.12/site-packages (from fastapi) (0.4.3)\n",
      "Requirement already satisfied: annotated-doc>=0.0.2 in ./.local/lib/python3.12/site-packages (from fastapi) (0.0.7)\n",
      "Requirement already satisfied: opentelemetry-api>=1.44.0 in /opt/conda/envs/anaconda-ai-2025.12-py312/lib/python3.12/site-packages (from fastapi) (1.44.0)\n",
      "Requirement already satisfied: click>=7.0 in /opt/conda/envs/anaconda-ai-2025.12-py312/lib/python3.12/site-packages (from uvicorn) (8.4.1)\n",
      "Requirement already satisfied: h11>=0.8 in /opt/conda/envs/anaconda-ai-2025.12-py312/lib/python3.12/site-packages (from uvicorn) (0.16.0)\n",
      "Requirement already satisfied: idna>=2.8 in /opt/conda/envs/anaconda-ai-2025.12-py312/lib/python3.12/site-packages (from anyio>=4.1.0->fastapi) (3.18)\n",
      "Requirement already satisfied: annotated-types>=0.6.0 in /opt/conda/envs/anaconda-ai-2025.12-py312/lib/python3.12/site-packages (from pydantic>=2.9.0->fastapi) (0.7.0)\n",
      "Requirement already satisfied: pydantic-core==2.46.4 in /opt/conda/envs/anaconda-ai-2025.12-py312/lib/python3.12/site-packages (from pydantic>=2.9.0->fastapi) (2.46.4)\n",
      "Note: you may need to restart the kernel to use updated packages.\n"
     ]
    }
   ],
   "source": [
    "%pip install fastapi uvicorn"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 2,
   "id": "be125ece-b5ca-4ac3-bc08-504c026ceede",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "FastAPI: 0.165.0\n",
      "FastAPI installed successfully\n"
     ]
    }
   ],
   "source": [
    "import fastapi\n",
    "import uvicorn\n",
    "\n",
    "print(\"FastAPI:\", fastapi.__version__)\n",
    "print(\"FastAPI installed successfully\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 3,
   "id": "4b09c66f-7487-45ea-b2aa-cbb7dc2f05f2",
   "metadata": {},
   "outputs": [],
   "source": [
    "import joblib\n",
    "import pandas as pd\n",
    "\n",
    "from fastapi import FastAPI\n",
    "from pydantic import BaseModel\n",
    "\n",
    "app = FastAPI()\n",
    "\n",
    "model = joblib.load(\"student_grade_model.pkl\")\n",
    "\n",
    "\n",
    "class StudentData(BaseModel):\n",
    "    gender: str\n",
    "    study_time_hours: float\n",
    "    attendance_percent: float\n",
    "    sleep_hours: float\n",
    "    parental_education: str\n",
    "    internet_access: str\n",
    "    extracurricular_activities: str\n",
    "    part_time_job: str\n",
    "    previous_grade: float\n",
    "\n",
    "\n",
    "@app.post(\"/predict\")\n",
    "def predict_grade(student: StudentData):\n",
    "\n",
    "    data = pd.DataFrame([student.model_dump()])\n",
    "\n",
    "    prediction = model.predict(data)[0]\n",
    "\n",
    "    return {\n",
    "        \"predicted_grade\": prediction\n",
    "    }"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 4,
   "id": "5fd785a8-f356-45da-b23c-8e082ce595af",
   "metadata": {},
   "outputs": [
    {
     "name": "stderr",
     "output_type": "stream",
     "text": [
      "INFO:     Started server process [707]\n",
      "INFO:     Waiting for application startup.\n",
      "INFO:     Application startup complete.\n",
      "ERROR:    [Errno 98] error while attempting to bind on address ('127.0.0.1', 8000): [errno 98] address already in use\n",
      "INFO:     Waiting for application shutdown.\n",
      "INFO:     Application shutdown complete.\n"
     ]
    },
    {
     "ename": "SystemExit",
     "evalue": "3",
     "output_type": "error",
     "traceback": [
      "An exception has occurred, use %tb to see the full traceback.\n",
      "\u001b[31mSystemExit\u001b[39m\u001b[31m:\u001b[39m 3\n"
     ]
    },
    {
     "name": "stderr",
     "output_type": "stream",
     "text": [
      "/opt/conda/envs/anaconda-ai-2025.12-py312/lib/python3.12/site-packages/IPython/core/interactiveshell.py:3756: UserWarning: To exit: use 'exit', 'quit', or Ctrl-D.\n",
      "  warn(\"To exit: use 'exit', 'quit', or Ctrl-D.\", stacklevel=1)\n"
     ]
    }
   ],
   "source": [
    "import nest_asyncio\n",
    "import uvicorn\n",
    "\n",
    "nest_asyncio.apply()\n",
    "\n",
    "config = uvicorn.Config(app, host=\"127.0.0.1\", port=8000)\n",
    "server = uvicorn.Server(config)\n",
    "\n",
    "await server.serve()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "d3534d72-1843-4fde-9308-816969594f75",
   "metadata": {},
   "outputs": [],
   "source": [
    "%pip install nest_asyncio"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "8bde4fd7-5448-41ca-a1af-e49d331801ff",
   "metadata": {},
   "outputs": [],
   "source": [
    "print(app)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "bfb09c32-5968-4b30-8501-69043c859145",
   "metadata": {},
   "outputs": [],
   "source": [
    "import nest_asyncio\n",
    "import uvicorn\n",
    "\n",
    "nest_asyncio.apply()\n",
    "\n",
    "uvicorn.run(app, host=\"127.0.0.1\", port=8000)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "95193ffe-6892-4c3f-a8f8-ad371b48486a",
   "metadata": {},
   "outputs": [],
   "source": [
    "import nest_asyncio\n",
    "import uvicorn\n",
    "\n",
    "nest_asyncio.apply()\n",
    "\n",
    "config = uvicorn.Config(\n",
    "    app,\n",
    "    host=\"127.0.0.1\",\n",
    "    port=8000\n",
    ")\n",
    "\n",
    "server = uvicorn.Server(config)\n",
    "\n",
    "await server.serve()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "b1d7e815-09a6-45f6-b415-8089917100c1",
   "metadata": {},
   "outputs": [],
   "source": [
    "import nest_asyncio\n",
    "import uvicorn\n",
    "\n",
    "nest_asyncio.apply()\n",
    "\n",
    "config = uvicorn.Config(\n",
    "    app,\n",
    "    host=\"127.0.0.1\",\n",
    "    port=8001\n",
    ")\n",
    "\n",
    "server = uvicorn.Server(config)\n",
    "\n",
    "await server.serve()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "0de799c9-065c-41ca-aaaf-050e25ecf18a",
   "metadata": {},
   "outputs": [],
   "source": [
    "!lsof -i :8000"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "858e6846-0902-46b8-9489-a8e10cfa0903",
   "metadata": {},
   "outputs": [],
   "source": [
    "!lsof -i :8001"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "9e1942a7-05c2-4811-acd8-ea677be04c08",
   "metadata": {},
   "outputs": [],
   "source": [
    "import socket\n",
    "\n",
    "def check_port(port):\n",
    "    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n",
    "    result = s.connect_ex((\"127.0.0.1\", port))\n",
    "    s.close()\n",
    "    \n",
    "    if result == 0:\n",
    "        print(f\"Port {port} busy hai\")\n",
    "    else:\n",
    "        print(f\"Port {port} free hai\")\n",
    "\n",
    "check_port(8000)\n",
    "check_port(8001)\n",
    "check_port(8002)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "9d8a8c27-88e2-4166-9c9f-a074d39f8b22",
   "metadata": {},
   "outputs": [],
   "source": [
    "import nest_asyncio\n",
    "import uvicorn\n",
    "\n",
    "nest_asyncio.apply()\n",
    "\n",
    "config = uvicorn.Config(\n",
    "    app,\n",
    "    host=\"127.0.0.1\",\n",
    "    port=8000\n",
    ")\n",
    "\n",
    "server = uvicorn.Server(config)\n",
    "\n",
    "await server.serve()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "bbe5f24c-b722-48ea-8fbf-b50e354053f0",
   "metadata": {},
   "outputs": [],
   "source": [
    "import os\n",
    "import signal\n",
    "import psutil\n",
    "\n",
    "current_pid = os.getpid()\n",
    "\n",
    "print(\"Current Jupyter PID:\", current_pid)\n",
    "\n",
    "for proc in psutil.process_iter([\"pid\", \"name\", \"cmdline\"]):\n",
    "    try:\n",
    "        cmd = \" \".join(proc.info[\"cmdline\"] or [])\n",
    "        \n",
    "        if \"uvicorn\" in cmd.lower() and proc.info[\"pid\"] != current_pid:\n",
    "            print(\"Uvicorn process mila:\", proc.info[\"pid\"])\n",
    "            proc.terminate()\n",
    "            \n",
    "    except (psutil.NoSuchProcess, psutil.AccessDenied):\n",
    "        pass"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "cd9de8ba-aba3-4255-83d5-320fd3f8b945",
   "metadata": {},
   "outputs": [],
   "source": [
    "import joblib\n",
    "import pandas as pd\n",
    "\n",
    "from fastapi import FastAPI\n",
    "from pydantic import BaseModel\n",
    "\n",
    "app = FastAPI()\n",
    "\n",
    "model = joblib.load(\"student_grade_model.pkl\")\n",
    "\n",
    "\n",
    "class StudentData(BaseModel):\n",
    "    gender: str\n",
    "    study_time_hours: float\n",
    "    attendance_percent: float\n",
    "    sleep_hours: float\n",
    "    parental_education: str\n",
    "    internet_access: str\n",
    "    extracurricular_activities: str\n",
    "    part_time_job: str\n",
    "    previous_grade: float\n",
    "\n",
    "\n",
    "@app.post(\"/predict\")\n",
    "def predict_grade(student: StudentData):\n",
    "    data = pd.DataFrame([student.model_dump()])\n",
    "    prediction = model.predict(data)[0]\n",
    "\n",
    "    return {\n",
    "        \"predicted_grade\": prediction\n",
    "    }"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "5444df4f-fc1f-43e5-85c3-18f70138db64",
   "metadata": {},
   "outputs": [],
   "source": [
    "import nest_asyncio\n",
    "import uvicorn\n",
    "\n",
    "nest_asyncio.apply()\n",
    "\n",
    "config = uvicorn.Config(\n",
    "    app,\n",
    "    host=\"127.0.0.1\",\n",
    "    port=8000\n",
    ")\n",
    "\n",
    "server = uvicorn.Server(config)\n",
    "\n",
    "await server.serve()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 5,
   "id": "32eaf179-2f63-4c1b-808a-4e08696e33a9",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Free port: 48371\n"
     ]
    }
   ],
   "source": [
    "import socket\n",
    "\n",
    "sock = socket.socket()\n",
    "sock.bind((\"127.0.0.1\", 0))\n",
    "\n",
    "PORT = sock.getsockname()[1]\n",
    "\n",
    "sock.close()\n",
    "\n",
    "print(\"Free port:\", PORT)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 6,
   "id": "b9c34068-c7f6-4b5b-8c16-d70361d95efa",
   "metadata": {},
   "outputs": [
    {
     "name": "stderr",
     "output_type": "stream",
     "text": [
      "INFO:     Started server process [707]\n",
      "INFO:     Waiting for application startup.\n",
      "INFO:     Application startup complete.\n",
      "INFO:     Uvicorn running on http://127.0.0.1:48371 (Press CTRL+C to quit)\n"
     ]
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "INFO:     127.0.0.1:51764 - \"POST /predict HTTP/1.1\" 200 OK\n",
      "INFO:     127.0.0.1:46138 - \"POST /predict HTTP/1.1\" 200 OK\n",
      "INFO:     127.0.0.1:55788 - \"POST /predict HTTP/1.1\" 200 OK\n",
      "INFO:     127.0.0.1:36072 - \"POST /predict HTTP/1.1\" 200 OK\n",
      "INFO:     127.0.0.1:36076 - \"POST /predict HTTP/1.1\" 200 OK\n",
      "INFO:     127.0.0.1:36080 - \"POST /predict HTTP/1.1\" 200 OK\n",
      "INFO:     127.0.0.1:36090 - \"POST /predict HTTP/1.1\" 200 OK\n"
     ]
    }
   ],
   "source": [
    "import threading\n",
    "import uvicorn\n",
    "\n",
    "def start_server():\n",
    "    uvicorn.run(\n",
    "        app,\n",
    "        host=\"127.0.0.1\",\n",
    "        port=PORT\n",
    "    )\n",
    "\n",
    "thread = threading.Thread(target=start_server, daemon=True)\n",
    "thread.start()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 7,
   "id": "5f3326f3-c7f2-40ca-ada1-7f7ab7103bde",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "http://127.0.0.1:48371/docs\n"
     ]
    }
   ],
   "source": [
    "import time\n",
    "time.sleep(2)\n",
    "\n",
    "print(f\"http://127.0.0.1:{PORT}/docs\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 9,
   "id": "4bbb42d2-994b-433e-be9e-1078b5768fea",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Status: 200\n",
      "Response: {'predicted_grade': 'C'}\n"
     ]
    }
   ],
   "source": [
    "import requests\n",
    "\n",
    "url = f\"http://127.0.0.1:{PORT}/predict\"\n",
    "\n",
    "data = {\n",
    "    \"gender\": \"Male\",\n",
    "    \"study_time_hours\": 2,\n",
    "    \"attendance_percent\": 85,\n",
    "    \"sleep_hours\": 7,\n",
    "    \"parental_education\": \"Bachelors\",\n",
    "    \"internet_access\": \"Yes\",\n",
    "    \"extracurricular_activities\": \"Yes\",\n",
    "    \"part_time_job\": \"No\",\n",
    "    \"previous_grade\": 75\n",
    "}\n",
    "\n",
    "response = requests.post(url, json=data)\n",
    "\n",
    "print(\"Status:\", response.status_code)\n",
    "print(\"Response:\", response.json())"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 11,
   "id": "1de1de29-0ec8-441e-ac51-72de1a7c8c3c",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/html": [
       "\n",
       "<!DOCTYPE html>\n",
       "<html>\n",
       "<head>\n",
       "    <title>Student Grade Predictor</title>\n",
       "</head>\n",
       "\n",
       "<body>\n",
       "\n",
       "<h2>Student Grade Predictor</h2>\n",
       "\n",
       "<form id=\"predictionForm\">\n",
       "\n",
       "    <label>Gender:</label>\n",
       "    <select id=\"gender\">\n",
       "        <option>Male</option>\n",
       "        <option>Female</option>\n",
       "    </select>\n",
       "    <br><br>\n",
       "\n",
       "    <label>Study Time (hours):</label>\n",
       "    <input type=\"number\" id=\"study_time_hours\" step=\"0.1\">\n",
       "    <br><br>\n",
       "\n",
       "    <label>Attendance (%):</label>\n",
       "    <input type=\"number\" id=\"attendance_percent\" step=\"0.1\">\n",
       "    <br><br>\n",
       "\n",
       "    <label>Sleep Hours:</label>\n",
       "    <input type=\"number\" id=\"sleep_hours\" step=\"0.1\">\n",
       "    <br><br>\n",
       "\n",
       "    <label>Parental Education:</label>\n",
       "    <select id=\"parental_education\">\n",
       "        <option>High School</option>\n",
       "        <option>Bachelors</option>\n",
       "        <option>Masters</option>\n",
       "        <option>PhD</option>\n",
       "    </select>\n",
       "    <br><br>\n",
       "\n",
       "    <label>Internet Access:</label>\n",
       "    <select id=\"internet_access\">\n",
       "        <option>Yes</option>\n",
       "        <option>No</option>\n",
       "    </select>\n",
       "    <br><br>\n",
       "\n",
       "    <label>Extracurricular Activities:</label>\n",
       "    <select id=\"extracurricular_activities\">\n",
       "        <option>Yes</option>\n",
       "        <option>No</option>\n",
       "    </select>\n",
       "    <br><br>\n",
       "\n",
       "    <label>Part Time Job:</label>\n",
       "    <select id=\"part_time_job\">\n",
       "        <option>Yes</option>\n",
       "        <option>No</option>\n",
       "    </select>\n",
       "    <br><br>\n",
       "\n",
       "    <label>Previous Grade:</label>\n",
       "    <input type=\"number\" id=\"previous_grade\" step=\"0.1\">\n",
       "    <br><br>\n",
       "\n",
       "    <button type=\"submit\">Predict Grade</button>\n",
       "\n",
       "</form>\n",
       "\n",
       "<h3 id=\"result\"></h3>\n",
       "\n",
       "<script>\n",
       "\n",
       "document.getElementById(\"predictionForm\").addEventListener(\"submit\", async function(event) {\n",
       "\n",
       "    event.preventDefault();\n",
       "\n",
       "    const data = {\n",
       "        gender: document.getElementById(\"gender\").value,\n",
       "        study_time_hours: Number(document.getElementById(\"study_time_hours\").value),\n",
       "        attendance_percent: Number(document.getElementById(\"attendance_percent\").value),\n",
       "        sleep_hours: Number(document.getElementById(\"sleep_hours\").value),\n",
       "        parental_education: document.getElementById(\"parental_education\").value,\n",
       "        internet_access: document.getElementById(\"internet_access\").value,\n",
       "        extracurricular_activities: document.getElementById(\"extracurricular_activities\").value,\n",
       "        part_time_job: document.getElementById(\"part_time_job\").value,\n",
       "        previous_grade: Number(document.getElementById(\"previous_grade\").value)\n",
       "    };\n",
       "\n",
       "    const response = await fetch(\n",
       "        \"http://127.0.0.1:43647/predict\",\n",
       "        {\n",
       "            method: \"POST\",\n",
       "            headers: {\n",
       "                \"Content-Type\": \"application/json\"\n",
       "            },\n",
       "            body: JSON.stringify(data)\n",
       "        }\n",
       "    );\n",
       "\n",
       "    const result = await response.json();\n",
       "\n",
       "    document.getElementById(\"result\").innerText =\n",
       "        \"Predicted Grade: \" + result.predicted_grade;\n",
       "\n",
       "});\n",
       "\n",
       "</script>\n",
       "\n",
       "</body>\n",
       "</html>\n"
      ],
      "text/plain": [
       "<IPython.core.display.HTML object>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "from IPython.display import HTML, display\n",
    "\n",
    "display(HTML(\"\"\"\n",
    "<!DOCTYPE html>\n",
    "<html>\n",
    "<head>\n",
    "    <title>Student Grade Predictor</title>\n",
    "</head>\n",
    "\n",
    "<body>\n",
    "\n",
    "<h2>Student Grade Predictor</h2>\n",
    "\n",
    "<form id=\"predictionForm\">\n",
    "\n",
    "    <label>Gender:</label>\n",
    "    <select id=\"gender\">\n",
    "        <option>Male</option>\n",
    "        <option>Female</option>\n",
    "    </select>\n",
    "    <br><br>\n",
    "\n",
    "    <label>Study Time (hours):</label>\n",
    "    <input type=\"number\" id=\"study_time_hours\" step=\"0.1\">\n",
    "    <br><br>\n",
    "\n",
    "    <label>Attendance (%):</label>\n",
    "    <input type=\"number\" id=\"attendance_percent\" step=\"0.1\">\n",
    "    <br><br>\n",
    "\n",
    "    <label>Sleep Hours:</label>\n",
    "    <input type=\"number\" id=\"sleep_hours\" step=\"0.1\">\n",
    "    <br><br>\n",
    "\n",
    "    <label>Parental Education:</label>\n",
    "    <select id=\"parental_education\">\n",
    "        <option>High School</option>\n",
    "        <option>Bachelors</option>\n",
    "        <option>Masters</option>\n",
    "        <option>PhD</option>\n",
    "    </select>\n",
    "    <br><br>\n",
    "\n",
    "    <label>Internet Access:</label>\n",
    "    <select id=\"internet_access\">\n",
    "        <option>Yes</option>\n",
    "        <option>No</option>\n",
    "    </select>\n",
    "    <br><br>\n",
    "\n",
    "    <label>Extracurricular Activities:</label>\n",
    "    <select id=\"extracurricular_activities\">\n",
    "        <option>Yes</option>\n",
    "        <option>No</option>\n",
    "    </select>\n",
    "    <br><br>\n",
    "\n",
    "    <label>Part Time Job:</label>\n",
    "    <select id=\"part_time_job\">\n",
    "        <option>Yes</option>\n",
    "        <option>No</option>\n",
    "    </select>\n",
    "    <br><br>\n",
    "\n",
    "    <label>Previous Grade:</label>\n",
    "    <input type=\"number\" id=\"previous_grade\" step=\"0.1\">\n",
    "    <br><br>\n",
    "\n",
    "    <button type=\"submit\">Predict Grade</button>\n",
    "\n",
    "</form>\n",
    "\n",
    "<h3 id=\"result\"></h3>\n",
    "\n",
    "<script>\n",
    "\n",
    "document.getElementById(\"predictionForm\").addEventListener(\"submit\", async function(event) {\n",
    "\n",
    "    event.preventDefault();\n",
    "\n",
    "    const data = {\n",
    "        gender: document.getElementById(\"gender\").value,\n",
    "        study_time_hours: Number(document.getElementById(\"study_time_hours\").value),\n",
    "        attendance_percent: Number(document.getElementById(\"attendance_percent\").value),\n",
    "        sleep_hours: Number(document.getElementById(\"sleep_hours\").value),\n",
    "        parental_education: document.getElementById(\"parental_education\").value,\n",
    "        internet_access: document.getElementById(\"internet_access\").value,\n",
    "        extracurricular_activities: document.getElementById(\"extracurricular_activities\").value,\n",
    "        part_time_job: document.getElementById(\"part_time_job\").value,\n",
    "        previous_grade: Number(document.getElementById(\"previous_grade\").value)\n",
    "    };\n",
    "\n",
    "    const response = await fetch(\n",
    "        \"http://127.0.0.1:43647/predict\",\n",
    "        {\n",
    "            method: \"POST\",\n",
    "            headers: {\n",
    "                \"Content-Type\": \"application/json\"\n",
    "            },\n",
    "            body: JSON.stringify(data)\n",
    "        }\n",
    "    );\n",
    "\n",
    "    const result = await response.json();\n",
    "\n",
    "    document.getElementById(\"result\").innerText =\n",
    "        \"Predicted Grade: \" + result.predicted_grade;\n",
    "\n",
    "});\n",
    "\n",
    "</script>\n",
    "\n",
    "</body>\n",
    "</html>\n",
    "\"\"\"))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 12,
   "id": "2392fd48-b79a-4ef9-95ff-a7f7833e5979",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "application/vnd.jupyter.widget-view+json": {
       "model_id": "34072faff7324fa182851295b7eabd76",
       "version_major": 2,
       "version_minor": 0
      },
      "text/plain": [
       "Dropdown(description='Gender:', options=('Male', 'Female'), value='Male')"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "application/vnd.jupyter.widget-view+json": {
       "model_id": "0dbe7d2c27ad4e8a97db5ecbbcc05302",
       "version_major": 2,
       "version_minor": 0
      },
      "text/plain": [
       "FloatText(value=0.0, description='Study:')"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "application/vnd.jupyter.widget-view+json": {
       "model_id": "b22e0e5f226b4707aeff1a9aecbeec1a",
       "version_major": 2,
       "version_minor": 0
      },
      "text/plain": [
       "FloatText(value=0.0, description='Attendance:')"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "application/vnd.jupyter.widget-view+json": {
       "model_id": "1bdb62d061534e46a5790d18628015b6",
       "version_major": 2,
       "version_minor": 0
      },
      "text/plain": [
       "FloatText(value=0.0, description='Sleep:')"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "application/vnd.jupyter.widget-view+json": {
       "model_id": "9b63a48fe6c74553b5b1b5a45da043d7",
       "version_major": 2,
       "version_minor": 0
      },
      "text/plain": [
       "Dropdown(description='Parent Edu:', options=('High School', 'Bachelors', 'Masters', 'PhD'), value='High School…"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "application/vnd.jupyter.widget-view+json": {
       "model_id": "222bc0dfd6e64ae68bf3746a50b35a64",
       "version_major": 2,
       "version_minor": 0
      },
      "text/plain": [
       "Dropdown(description='Internet:', options=('Yes', 'No'), value='Yes')"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "application/vnd.jupyter.widget-view+json": {
       "model_id": "1ade921453b146af9f6272b83c8c51e4",
       "version_major": 2,
       "version_minor": 0
      },
      "text/plain": [
       "Dropdown(description='Extra:', options=('Yes', 'No'), value='Yes')"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "application/vnd.jupyter.widget-view+json": {
       "model_id": "a068ccd5a89b44488698a87bb0c82858",
       "version_major": 2,
       "version_minor": 0
      },
      "text/plain": [
       "Dropdown(description='Part Job:', options=('Yes', 'No'), value='Yes')"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "application/vnd.jupyter.widget-view+json": {
       "model_id": "8e03da07371f494bb12e05acd5ca2c0b",
       "version_major": 2,
       "version_minor": 0
      },
      "text/plain": [
       "FloatText(value=0.0, description='Previous:')"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "application/vnd.jupyter.widget-view+json": {
       "model_id": "cb58e1c930cc46f2ba0c4e315e9751fa",
       "version_major": 2,
       "version_minor": 0
      },
      "text/plain": [
       "Button(description='Predict Grade', style=ButtonStyle())"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "data": {
      "application/vnd.jupyter.widget-view+json": {
       "model_id": "e48f4355edb24c1a9327f448fa141a7d",
       "version_major": 2,
       "version_minor": 0
      },
      "text/plain": [
       "Output()"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "import ipywidgets as widgets\n",
    "from IPython.display import display\n",
    "import requests\n",
    "\n",
    "# Input fields\n",
    "gender = widgets.Dropdown(\n",
    "    options=[\"Male\", \"Female\"],\n",
    "    description=\"Gender:\"\n",
    ")\n",
    "\n",
    "study_time = widgets.FloatText(\n",
    "    description=\"Study:\"\n",
    ")\n",
    "\n",
    "attendance = widgets.FloatText(\n",
    "    description=\"Attendance:\"\n",
    ")\n",
    "\n",
    "sleep = widgets.FloatText(\n",
    "    description=\"Sleep:\"\n",
    ")\n",
    "\n",
    "parental = widgets.Dropdown(\n",
    "    options=[\"High School\", \"Bachelors\", \"Masters\", \"PhD\"],\n",
    "    description=\"Parent Edu:\"\n",
    ")\n",
    "\n",
    "internet = widgets.Dropdown(\n",
    "    options=[\"Yes\", \"No\"],\n",
    "    description=\"Internet:\"\n",
    ")\n",
    "\n",
    "extra = widgets.Dropdown(\n",
    "    options=[\"Yes\", \"No\"],\n",
    "    description=\"Extra:\"\n",
    ")\n",
    "\n",
    "job = widgets.Dropdown(\n",
    "    options=[\"Yes\", \"No\"],\n",
    "    description=\"Part Job:\"\n",
    ")\n",
    "\n",
    "previous = widgets.FloatText(\n",
    "    description=\"Previous:\"\n",
    ")\n",
    "\n",
    "button = widgets.Button(\n",
    "    description=\"Predict Grade\"\n",
    ")\n",
    "\n",
    "output = widgets.Output()\n",
    "\n",
    "\n",
    "def predict_grade(b):\n",
    "\n",
    "    data = {\n",
    "        \"gender\": gender.value,\n",
    "        \"study_time_hours\": study_time.value,\n",
    "        \"attendance_percent\": attendance.value,\n",
    "        \"sleep_hours\": sleep.value,\n",
    "        \"parental_education\": parental.value,\n",
    "        \"internet_access\": internet.value,\n",
    "        \"extracurricular_activities\": extra.value,\n",
    "        \"part_time_job\": job.value,\n",
    "        \"previous_grade\": previous.value\n",
    "    }\n",
    "\n",
    "    url = f\"http://127.0.0.1:{PORT}/predict\"\n",
    "\n",
    "    response = requests.post(url, json=data)\n",
    "\n",
    "    with output:\n",
    "        output.clear_output()\n",
    "        print(\"Predicted Grade:\", response.json()[\"predicted_grade\"])\n",
    "\n",
    "\n",
    "button.on_click(predict_grade)\n",
    "\n",
    "display(\n",
    "    gender,\n",
    "    study_time,\n",
    "    attendance,\n",
    "    sleep,\n",
    "    parental,\n",
    "    internet,\n",
    "    extra,\n",
    "    job,\n",
    "    previous,\n",
    "    button,\n",
    "    output\n",
    ")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 13,
   "id": "ea66ac8f-32f7-44cb-92bd-0c645171e8bc",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "requirements.txt created successfully\n"
     ]
    }
   ],
   "source": [
    "import subprocess\n",
    "import sys\n",
    "\n",
    "packages = [\n",
    "    \"pandas\",\n",
    "    \"scikit-learn\",\n",
    "    \"joblib\",\n",
    "    \"fastapi\",\n",
    "    \"uvicorn\",\n",
    "    \"pydantic\"\n",
    "]\n",
    "\n",
    "with open(\"requirements.txt\", \"w\") as f:\n",
    "    for package in packages:\n",
    "        result = subprocess.run(\n",
    "            [sys.executable, \"-m\", \"pip\", \"show\", package],\n",
    "            capture_output=True,\n",
    "            text=True\n",
    "        )\n",
    "\n",
    "        version = None\n",
    "\n",
    "        for line in result.stdout.splitlines():\n",
    "            if line.startswith(\"Version:\"):\n",
    "                version = line.split(\":\")[1].strip()\n",
    "                break\n",
    "\n",
    "        if version:\n",
    "            f.write(f\"{package}=={version}\\n\")\n",
    "\n",
    "print(\"requirements.txt created successfully\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 14,
   "id": "bc131217-42a8-47aa-901c-84f179f7ffc7",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "pandas==2.3.3\n",
      "scikit-learn==1.9.0\n",
      "joblib==1.5.3\n",
      "fastapi==0.165.0\n",
      "uvicorn==0.52.4\n",
      "pydantic==2.13.4\n",
      "\n"
     ]
    }
   ],
   "source": [
    "with open(\"requirements.txt\", \"r\") as f:\n",
    "    print(f.read())\n",
    "    "
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 15,
   "id": "936aca24-594a-47a6-9a8e-f976663c97c0",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "main.py created successfully\n"
     ]
    }
   ],
   "source": [
    "main_code = \"\"\"\n",
    "import joblib\n",
    "import pandas as pd\n",
    "\n",
    "from fastapi import FastAPI\n",
    "from pydantic import BaseModel\n",
    "\n",
    "\n",
    "app = FastAPI(\n",
    "    title=\"Student Grade Predictor API\",\n",
    "    description=\"API for predicting student final grades\",\n",
    "    version=\"1.0.0\"\n",
    ")\n",
    "\n",
    "\n",
    "model = joblib.load(\"student_grade_model.pkl\")\n",
    "\n",
    "\n",
    "class StudentData(BaseModel):\n",
    "    gender: str\n",
    "    study_time_hours: float\n",
    "    attendance_percent: float\n",
    "    sleep_hours: float\n",
    "    parental_education: str\n",
    "    internet_access: str\n",
    "    extracurricular_activities: str\n",
    "    part_time_job: str\n",
    "    previous_grade: float\n",
    "\n",
    "\n",
    "@app.get(\"/\")\n",
    "def home():\n",
    "    return {\n",
    "        \"message\": \"Student Grade Predictor API is running\"\n",
    "    }\n",
    "\n",
    "\n",
    "@app.post(\"/predict\")\n",
    "def predict_grade(student: StudentData):\n",
    "\n",
    "    data = pd.DataFrame([student.model_dump()])\n",
    "\n",
    "    prediction = model.predict(data)[0]\n",
    "\n",
    "    return {\n",
    "        \"predicted_grade\": prediction\n",
    "    }\n",
    "\"\"\"\n",
    "\n",
    "\n",
    "with open(\"main.py\", \"w\") as f:\n",
    "    f.write(main_code)\n",
    "\n",
    "print(\"main.py created successfully\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 16,
   "id": "ffce48f9-1d29-46c8-80ed-e792c4dd8dae",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\n",
      "import joblib\n",
      "import pandas as pd\n",
      "\n",
      "from fastapi import FastAPI\n",
      "from pydantic import BaseModel\n",
      "\n",
      "\n",
      "app = FastAPI(\n",
      "    title=\"Student Grade Predictor API\",\n",
      "    description=\"API for predicting student final grades\",\n",
      "    version=\"1.0.0\"\n",
      ")\n",
      "\n",
      "\n",
      "model = joblib.load(\"student_grade_model.pkl\")\n",
      "\n",
      "\n",
      "class StudentData(BaseModel):\n",
      "    gender: str\n",
      "    study_time_hours: float\n",
      "    attendance_percent: float\n",
      "    sleep_hours: float\n",
      "    parental_education: str\n",
      "    internet_access: str\n",
      "    extracurricular_activities: str\n",
      "    part_time_job: str\n",
      "    previous_grade: float\n",
      "\n",
      "\n",
      "@app.get(\"/\")\n",
      "def home():\n",
      "    return {\n",
      "        \"message\": \"Student Grade Predictor API is running\"\n",
      "    }\n",
      "\n",
      "\n",
      "@app.post(\"/predict\")\n",
      "def predict_grade(student: StudentData):\n",
      "\n",
      "    data = pd.DataFrame([student.model_dump()])\n",
      "\n",
      "    prediction = model.predict(data)[0]\n",
      "\n",
      "    return {\n",
      "        \"predicted_grade\": prediction\n",
      "    }\n",
      "\n"
     ]
    }
   ],
   "source": [
    "with open(\"main.py\", \"r\") as f:\n",
    "    print(f.read())"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 17,
   "id": "bd96ecf9-fa21-4073-8a4c-574c51094478",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "main.py: True\n",
      "model: True\n",
      "requirements: True\n"
     ]
    }
   ],
   "source": [
    "import os\n",
    "\n",
    "print(\"main.py:\", os.path.exists(\"main.py\"))\n",
    "print(\"model:\", os.path.exists(\"student_grade_model.pkl\"))\n",
    "print(\"requirements:\", os.path.exists(\"requirements.txt\"))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 18,
   "id": "0f633ea3-b486-44ae-a746-65947e5fe6fb",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "<fastapi.applications.FastAPI object at 0x798cf5a12ff0>\n"
     ]
    }
   ],
   "source": [
    "import main\n",
    "\n",
    "print(main.app)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 19,
   "id": "73a8f8a5-2b94-4401-b688-0b822e130b9a",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Status: 200\n",
      "Response: {'message': 'Student Grade Predictor API is running'}\n"
     ]
    },
    {
     "name": "stderr",
     "output_type": "stream",
     "text": [
      "/home/b98b5357-5deb-4b4b-a646-14d4a32bc2c3/.local/lib/python3.12/site-packages/fastapi/testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.\n",
      "  from starlette.testclient import TestClient as TestClient  # noqa\n"
     ]
    }
   ],
   "source": [
    "from fastapi.testclient import TestClient\n",
    "\n",
    "client = TestClient(main.app)\n",
    "\n",
    "response = client.get(\"/\")\n",
    "\n",
    "print(\"Status:\", response.status_code)\n",
    "print(\"Response:\", response.json())"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 20,
   "id": "ff864e25-6bcb-4384-9948-8de1a84c8e80",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Status: 200\n",
      "Response: {'predicted_grade': 'A'}\n"
     ]
    }
   ],
   "source": [
    "data = {\n",
    "    \"gender\": \"Male\",\n",
    "    \"study_time_hours\": 5,\n",
    "    \"attendance_percent\": 85,\n",
    "    \"sleep_hours\": 7,\n",
    "    \"parental_education\": \"Bachelors\",\n",
    "    \"internet_access\": \"Yes\",\n",
    "    \"extracurricular_activities\": \"Yes\",\n",
    "    \"part_time_job\": \"No\",\n",
    "    \"previous_grade\": 75\n",
    "}\n",
    "\n",
    "response = client.post(\"/predict\", json=data)\n",
    "\n",
    "print(\"Status:\", response.status_code)\n",
    "print(\"Response:\", response.json())"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 21,
   "id": "e65069a3-8961-4664-b916-235f5f22b91a",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "<fastapi.applications.FastAPI object at 0x798cf5a12ff0>\n"
     ]
    }
   ],
   "source": [
    "import main\n",
    "print(main.app)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 22,
   "id": "96b6d3eb-b97a-4438-92dc-f849656e96dd",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Status: 200\n",
      "Response: {'message': 'Student Grade Predictor API is running'}\n"
     ]
    }
   ],
   "source": [
    "from fastapi.testclient import TestClient\n",
    "\n",
    "client = TestClient(main.app)\n",
    "\n",
    "response = client.get(\"/\")\n",
    "\n",
    "print(\"Status:\", response.status_code)\n",
    "print(\"Response:\", response.json())"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 23,
   "id": "c44438c0-795c-47b4-ad4f-e2de46c2e812",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Status: 200\n",
      "Response: {'predicted_grade': 'A'}\n"
     ]
    }
   ],
   "source": [
    "data = {\n",
    "    \"gender\": \"Male\",\n",
    "    \"study_time_hours\": 5,\n",
    "    \"attendance_percent\": 85,\n",
    "    \"sleep_hours\": 7,\n",
    "    \"parental_education\": \"Bachelors\",\n",
    "    \"internet_access\": \"Yes\",\n",
    "    \"extracurricular_activities\": \"Yes\",\n",
    "    \"part_time_job\": \"No\",\n",
    "    \"previous_grade\": 75\n",
    "}\n",
    "\n",
    "response = client.post(\"/predict\", json=data)\n",
    "\n",
    "print(\"Status:\", response.status_code)\n",
    "print(\"Response:\", response.json())"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 24,
   "id": "7e5512d1-a5c7-422d-921a-096faf78dd66",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "200\n",
      "{'predicted_grade': 'A'}\n"
     ]
    }
   ],
   "source": [
    "print(response.status_code)\n",
    "print(response.json())"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 25,
   "id": "a964113f-32ac-4558-93f1-7045b7163e70",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "/home/b98b5357-5deb-4b4b-a646-14d4a32bc2c3\n",
      "['.local', 'house-price-prediction.ipynb', '.jupyter', '.pythonstartup.py', '.cache', '.ipython', 'Untitled.ipynb', 'README.ipynb', 'Untitled2.ipynb', 'Untitled11.ipynb', 'Untitled5.ipynb', 'house_prices.csv', 'Untitled9.ipynb', 'Untitled7.ipynb', '.vimrc', '__pycache__', 'final_dataset.csv', 'score_main.py', 'anaconda_projects', '.anaconda', 'Untitled3.ipynb', '.conda', 'Untitled1.ipynb', 'Untitled12.ipynb', 'student_performance_dataset.csv', '.npm', 'Untitled10.ipynb', '.virtualenvs', '.gitconfig', 'house_prices_dataset.csv', '.ipynb_checkpoints', 'Untitled8.ipynb', 'Untitled4.ipynb', 'ai goal_coach', '.config', 'main.py', 'Untitled6.ipynb', '.profile', 'student_grade_model.pkl', 'requirements.txt', 'untitled.txt', '.bashrc']\n"
     ]
    }
   ],
   "source": [
    "import os\n",
    "\n",
    "print(os.getcwd())\n",
    "print(os.listdir())\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 26,
   "id": "1c5b56e1-3e16-497d-8039-59532163b389",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Model size: 1.86 MB\n"
     ]
    }
   ],
   "source": [
    "import os\n",
    "\n",
    "size_mb = os.path.getsize(\"student_grade_model.pkl\") / (1024 * 1024)\n",
    "print(f\"Model size: {size_mb:.2f} MB\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "48341541-8879-41f0-8a48-523945d03b20",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "anaconda-ai-2025.12-py312",
   "language": "python",
   "name": "conda-env-anaconda-ai-2025.12-py312-py"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.12.13"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
