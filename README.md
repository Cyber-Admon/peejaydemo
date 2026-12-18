# Peejay Kennel | WhatsApp grooming assistant

Sam is a WhatsApp assistant for a dog grooming business. It answers questions about services, prices and vaccination requirements, then asks for the details the kennel needs to arrange a visit. A returning customer can pick up the conversation after the server restarts.

For example, if an owner asks how much a full groom costs for a medium dog, Sam can use the kennel's starting price of $95 and ask for the next missing detail. The kennel can change its prices and policies in [knowledge_base.txt](knowledge_base.txt).

## How Sam answers a message

1. Twilio sends the WhatsApp message to the Flask webhook at `POST /whatsapp`. The app uses the sender's number to look up recent messages and a sample client profile.
2. LangChain searches a local Chroma index for the two passages most relevant to the question. The index uses OpenAI embeddings.
3. GPT-4o mini receives the retrieved passages, the client profile and up to 800 characters of recent conversation. Sam's instructions favour short replies and one follow-up question at a time.
4. Flask checks the incoming text for urgent keywords, saves the exchange and returns a TwiML message to Twilio.

**Demo scope.** Sam collects appointment preferences. A staff member still needs to check availability, confirm the booking and handle payment. The urgent-message rule substitutes a fixed reply promising manager follow-up. The demo has no staff notification integration, so connect one or change that reply before using it with customers.

## Run locally

Use Python 3.11 and an OpenAI API key with access to embeddings and GPT-4o mini. A Twilio account is only needed to exchange messages through WhatsApp.

### 1. Clone the project

```sh
git clone https://github.com/Cyber-Admon/peejaydemo.git
cd peejaydemo
python -m venv .venv
```

Activate the virtual environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

### 2. Install the dependencies

```sh
python -m pip install -r requirements.txt langchain-text-splitters
```

[The bot](salon_logic.py) imports `langchain_text_splitters` directly, so the command includes it explicitly.

### 3. Configure OpenAI

Create a `.env` file beside [main.py](main.py) and add your key.

```dotenv
OPENAI_API_KEY=your_openai_api_key
```

### 4. Start the server

From the repository root, run the following command.

```sh
python main.py
```

Flask listens on port `4000`. The app reads the knowledge base and adds embeddings to `./db_peejay` during startup. Repeated starts can add duplicate passages. For a clean rebuild after changing the knowledge base, stop the app and move the existing index folder aside before restarting.

## Test the webhook

With the server running, open a second terminal and send a form-encoded request. In Windows PowerShell, use `curl.exe` in place of `curl`.

```sh
curl -X POST http://127.0.0.1:4000/whatsapp --data-urlencode "From=whatsapp:+1234567890" --data-urlencode "Body=How much is a full groom for a medium dog?"
```

The response should be TwiML containing Sam's reply. This request uses the sample profile for Alex and Luna in `CLIENT_DB`. Send another question with the same number to test follow-up context, or change the number to try the new guest flow.

| Try sending | What to check |
| --- | --- |
| "Which vaccinations do you require?" | The reply should reflect the vaccination policy in the knowledge base. |
| "What time do you close on Saturday?" | The listed closing time is 5 pm. |
| "My dog is hurt." | The fixed escalation message should replace the generated reply. |

Each test uses the OpenAI API. The keyword check runs after the model generates a reply.

## Connect WhatsApp

Configure a Twilio WhatsApp Sandbox or WhatsApp sender to forward incoming messages to the app's public HTTPS URL ending in `/whatsapp`. Choose HTTP `POST`. Twilio supplies the `From` and `Body` fields and delivers the returned TwiML reply.

Before exposing the endpoint, disable Flask debug mode and add Twilio request signature validation. The local entry point enables debugging.

## Customise the demo

| File | What to change |
| --- | --- |
| [knowledge_base.txt](knowledge_base.txt) | Opening hours, vaccination rules, grooming prices, add-ons and the booking checklist. |
| [salon_logic.py](salon_logic.py) | Sam's instructions, retrieval settings and model configuration. |
| [main.py](main.py) | Sample customers, webhook handling, session storage and urgent keywords. |
| [requirements.txt](requirements.txt) | Python dependencies. |

The app keeps the last 2,000 characters of each sender's conversation in `sessions.json` beside `main.py`. This file can contain phone numbers, names and pet health details. Add `sessions.json` to `.gitignore` before testing with real customers. The JSON file is intended for a single-process demo. Use shared storage if you run multiple workers.

