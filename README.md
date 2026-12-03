# DisasterIntel – BERT-Based Disaster Message Classification

**Live Application:** https://disasterintel-ai.duckdns.org  
**API Documentation:** https://disasterintel-ai.duckdns.org/docs  
**GitHub:** https://github.com/komerlasaisrinivas/DisasterIntel

## Overview

DisasterIntel is an NLP-based disaster intelligence platform that classifies disaster-related messages into humanitarian categories using a fine-tuned BERT model.

The application helps identify important information from messages, including injured people, infrastructure damage, evacuation needs, rescue operations and requests for urgent assistance.

Users can submit messages through a web interface and receive a predicted category, confidence score and class probability distribution.

## Key Features

- BERT-based text classification.
- Classification across 10 humanitarian categories.
- Context-aware natural language processing using Transformers.
- Real-time predictions through FastAPI.
- Confidence scores and class probability distribution.
- Interactive web interface.
- REST API for programmatic predictions.
- Cloud deployment using AWS EC2.
- HTTPS support through Nginx and Let's Encrypt.

## Transformers and BERT Architecture

DisasterIntel uses **BERT (Bidirectional Encoder Representations from Transformers)**, a Transformer-based language model developed for understanding natural language.

Transformers use **self-attention** to identify relationships between words across a sequence. BERT uses bidirectional context to generate contextual text representations.

Important concepts used in this project:

- **Tokenization:** Converts input messages into tokens that the BERT model can process.
- **Self-Attention:** Helps the model identify relationships between different words in a message.
- **Bidirectional Context:** BERT considers both left and right context when learning word representations.
- **Contextual Embeddings:** Generates representations whose meaning depends on surrounding words.
- **Fine-Tuning:** Adapts the pretrained BERT model to the disaster and humanitarian message classification task.
- **Classification Head:** Produces scores for the 10 target categories.

### Prediction Pipeline

```text
Input Disaster Message
         |
         v
BERT Tokenizer
         |
         v
Input IDs and Attention Mask
         |
         v
BERT Transformer Encoder
         |
         v
Contextual Text Representation
         |
         v
Classification Layer
         |
         v
Softmax Probabilities
         |
         v
Predicted Humanitarian Category
```

## Model Information

| Property | Details |
|---|---|
| Model | BERT |
| Architecture | BERT Base |
| Model Type | Transformer Encoder |
| Task | Multi-class text classification |
| Dataset | HumAID |
| Number of classes | 10 |
| Maximum sequence length | 128 tokens |
| Test samples | 15,160 |

## Evaluation Results

| Metric | Result |
|---|---:|
| Test Accuracy | 78.48% |
| Macro F1 Score | 76.53% |

These results are measured on the held-out test dataset.

## Classification Categories

1. Caution and Advice
2. Displaced People and Evacuations
3. Infrastructure and Utility Damage
4. Injured or Dead People
5. Missing or Found People
6. Not Humanitarian
7. Other Relevant Information
8. Requests or Urgent Needs
9. Rescue, Volunteering or Donation Effort
10. Sympathy and Support

## System Architecture

```text
                 User
                   |
                   v
          Web Application
                   |
                   v
             FastAPI
                   |
                   v
          BERT Transformer
                   |
                   v
          Text Classification
                   |
                   v
       Predicted Category + Confidence
                   |
                   v
             User Interface
```

## Technology Stack

**Machine Learning and NLP**
- Python
- PyTorch
- Hugging Face Transformers
- BERT
- Tokenizers

**Backend**
- FastAPI
- Uvicorn

**Frontend**
- HTML
- CSS
- JavaScript

**Deployment**
- AWS EC2
- Ubuntu
- Nginx
- systemd
- DuckDNS
- Let's Encrypt SSL

## API Usage

### Endpoint

`POST /predict`

### Request

```json
{
  "text": "Several people are injured near the collapsed building after the earthquake."
}
```

### Response

```json
{
  "text": "Several people are injured near the collapsed building after the earthquake.",
  "predicted_class": "injured_or_dead_people",
  "confidence": 0.95,
  "probabilities": {
    "injured_or_dead_people": 0.95
  }
}
```

The probability above is illustrative. Actual responses contain probabilities for all 10 categories.

## Deployment

DisasterIntel is deployed on an AWS EC2 Ubuntu instance.

### Deployment Architecture

```text
User's Browser
      |
      | HTTPS
      v
DuckDNS Domain
      |
      v
AWS EC2 Ubuntu Instance
      |
      v
Nginx Reverse Proxy
      |
      v
FastAPI Application (Uvicorn)
      |
      v
BERT Model
      |
      v
Predicted Category and Confidence
```

### Deployment Components

| Component | Purpose |
|---|---|
| AWS EC2 | Hosts the application and model |
| Ubuntu | Server operating system |
| FastAPI and Uvicorn | Serves the prediction API |
| systemd | Manages the application service |
| Nginx | Reverse proxy for incoming web traffic |
| DuckDNS | Provides the application domain |
| Let's Encrypt | Provides the SSL/TLS certificate for HTTPS |

Nginx receives web traffic and forwards requests to the FastAPI application. The application is managed as a systemd service. HTTPS is configured using a Let's Encrypt certificate.

**Live Application:** https://disasterintel-ai.duckdns.org  
**Interactive API Docs:** https://disasterintel-ai.duckdns.org/docs

## Project Structure

```text
DisasterIntel/
│
├── app/
│   ├── main.py
│   └── templates/
│       └── index.html
│
├── config.json
├── tokenizer.json
├── tokenizer_config.json
├── model.safetensors
├── label_mapping.json
├── .gitignore
└── README.md
```

Additional evaluation files and configuration artifacts may also be present.

## Limitations

- Predictions depend on the quality and context of the submitted message.
- The model may confuse semantically similar humanitarian categories.
- Predictions should support, not replace, human assessment during emergencies.
- The model is not a substitute for emergency services.

## Future Improvements

- Improve classification performance on difficult and underrepresented categories.
- Add explainability for model predictions.
- Develop a monitoring and feedback mechanism.
- Explore multilingual disaster message classification.
- Evaluate performance on real-world disaster communication streams.

## Author

**Sai Srinivas Komerla**

GitHub: https://github.com/komerlasaisrinivas
