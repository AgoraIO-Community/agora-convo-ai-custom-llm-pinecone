# Building a RAG-Powered AI for Agora Conversational AI with Pinecone and Node.js

If you've ever deployed a conversational AI agent, you've hit this wall: your LLM hallucinates product details, can't answer questions about last week's documentation updates, or gives generic responses when users need domain-specific expertise. The model is fluent, but it doesn't know _your_ information.

**Retrieval-Augmented Generation (RAG)** solves this by treating your LLM as a reasoning engine rather than a knowledge store. Instead of hoping the model "remembers" information from training, RAG retrieves relevant context from a knowledge base at query time and hands it to the model as part of the prompt. The result: responses grounded in your actual data, with the flexibility to stay current as your information changes.

The architecture is straightforward—embed your documents into vectors, store them in a database like **Pinecone**, and retrieve the most relevant chunks when a user asks a question. But getting this to work in a _real-time voice conversation_ introduces constraints that tutorial blog posts usually skip: sub-second retrieval latency, streaming responses, and maintaining conversational context across multiple turns.

**Agora's Conversational AI Engine** handles the real-time voice infrastructure—audio streaming, speech-to-text, and text-to-speech—with the low latency voice applications demand. By integrating Pinecone-powered RAG into an Agora agent, you get a conversational AI that can:

- Answer questions from your own knowledge base with low hallucination rates
- Stay synchronized with your latest documentation, product catalogs, or support content
- Respond in real time without the lag that kills conversational flow

This guide walks through the integration end-to-end: setting up Pinecone for semantic search, connecting it to Agora's agent framework, and handling the retrieval-augmentation loop within the constraints of a live voice conversation. Whether you're building a technical support bot, a shopping assistant, or a domain-specific advisor, you'll see how to move from proof-of-concept to production-ready RAG.

## Prerequisites

- [An Agora Account](https://www.agora.io/en/signup/) - The first 10K minutes each month are free
- Conversational AI Service activated on your AppID (https://docs.agora.io/en/conversational-ai/get-started/manage-agora-account)
- A Pinecone Account (https://www.pinecone.io/signup)
- An OpenAI Account (https://auth.openai.com/create-account)
- Node.js (v18+)
- Nodemon
- A basic understanding of Node.js and Express.js

## Project Setup

We'll build this as a Node.js backend that sits between Agora's Conversational AI and OpenAI's API, adding RAG capabilities in the middle. This backend will handle receiving the requests from Agora's Conversational AI, interacting with Pinecone for semantic search, and injecting the retrieved context before sending the request to OpenAI for generation.

This keeps the RAG logic separate from Agora's infrastructure and gives you full control over retrieval strategy.

Let's setup the project:

```bash
mkdir agora-convo-ai-pinecone
cd agora-convo-ai-pinecone
npm init -y
```

Install the core dependencies:

```bash
npm install express @pinecone-database/pinecone dotenv cors axios uuid
```

We're using Express for routing, Pinecone's SDK for vector operations, and axios for LLM API calls. The uuid package will generate unique IDs for our vector records.

As we go through this guide, you'll have to create new files in specific directories. So, before we start let's create these new directories. I like to keep utilities and routes separated for maintainability:

```bash
mkdir -p src/routes src/utils
touch .env server.js src/routes/chatCompletionRouter.js src/routes/pineconeRouter.js src/utils/pineconeConfig.js src/utils/pineconeService.js
```

Your project directory should now have a structure like this:

```
├── node_modules/
├── src/
│   ├── routes/
│   │   ├── chatCompletionRouter.js
│   │   └── pineconeRouter.js
│   └── utils/
│       ├── pineconeConfig.js
│       └── pineconeService.js
├── .env
├── package.json
└── server.js
```

Next, Update `package.json` to add run scripts:

```json
"scripts": {
  "start": "node server.js",
  "dev": "nodemon server.js"
}
```

### Configure Environment Variables

Add these environment variables to your `.env` file. We'll need API keys for both OpenAI (for embeddings and completions) and Pinecone (for vector storage):

```bash
# LLM API (OpenAI by default)
LLM_API_KEY=your_llm_api_key

# Pinecone Configuration
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_ENVIRONMENT=your_pinecone_environment
PINECONE_INDEX_NAME=your_pinecone_index_name

# Server Configuration
PORT=3000
```

**Important:** We're using OpenAI's `text-embedding-3-small` (1536 dimensions) throughout this guide. When you create your Pinecone index, set the dimension to 1536. If you switch to a different embedding model later—like `text-embedding-3-large` (3072 dimensions) or an open-source alternative, you'll need to recreate the index with matching dimensions. Mismatched dimensions will throw errors at query time, not during initialization, so try tocatch this early.

### Set Up the Express Server

Now let's build the Express application in `server.js`. This will serve as the entry point for our RAG-enhanced proxy:

```javascript
import express from 'express';
import dotenv from 'dotenv';
import cors from 'cors';
import chatCompletionRouter from './routes/chatCompletionRouter.js';
import pineconeRouter from './routes/pineconeRouter.js';

// Load environment variables
dotenv.config();

// Initialize Express application
const app = express();
const PORT = process.env.PORT || 3000;

// Configure global middleware
app.use(cors());
app.use(express.json());

// Register API routes
app.use('/chat/completions', chatCompletionRouter); // RAG-augmented completion endpoint (Agora agent hits this)
app.use('/rag/pinecone', pineconeRouter); // Pinecone CRUD endpoints (for managing your knowledge base)

// Start the server
app.listen(PORT, () => {
  console.log(`Server is running on port ${PORT}`);
});
```

We've set up two main routes: `/chat/completions` for the LLM proxy (where the RAG magic happens) and `/rag/pinecone` for managing our vector database.

The `/chat/completions` endpoint mimics OpenAI's API interface, Agora's agent will call this exactly like it would call OpenAI directly. Our server will handle the request, run semantic search against Pinecone, and inject the retrieved context before forwarding to the LLM. The `/rag/pinecone` routes handle knowledge base ingestion: upserting documents, querying vectors, and managing your index.

Start the server:

```bash
npm run dev
```

## Build the Pinecone Vector Service

This is where we implement the core RAG functionality. We need three things: a Pinecone client configuration, embedding generation, and CRUD operations for our vector database. Think of this as the "memory" layer for our AI.

The workflow is straightforward: convert text to embeddings using OpenAI, store those embeddings in Pinecone with metadata, and retrieve relevant vectors when needed. Let's build it.

#### src/utils/pineconeConfig.js

```javascript
/**
 * Pinecone Configuration
 * Sets up and exports the Pinecone client
 */
import { Pinecone } from '@pinecone-database/pinecone';
import axios from 'axios';

// Initialize Pinecone client
export const initPinecone = async () => {
  try {
    // Check for required environment variables
    if (!process.env.PINECONE_API_KEY) {
      throw new Error('PINECONE_API_KEY environment variable is required');
    }

    if (!process.env.PINECONE_INDEX_NAME) {
      throw new Error('PINECONE_INDEX_NAME environment variable is required');
    }

    if (!process.env.PINECONE_ENVIRONMENT) {
      throw new Error('PINECONE_ENVIRONMENT environment variable is required');
    }

    // Initialize the Pinecone client with axios
    const pinecone = new Pinecone({
      apiKey: process.env.PINECONE_API_KEY,
      fetchApi: async (url, options) => {
        const response = await axios({
          url,
          method: options?.method || 'GET',
          headers: options?.headers,
          data: options?.body,
        });

        return {
          ok: true,
          status: response.status,
          json: async () => response.data,
          text: async () => JSON.stringify(response.data),
        };
      },
    });

    console.log('Pinecone client initialized successfully');

    // Get the index
    const index = pinecone.index(process.env.PINECONE_INDEX_NAME);

    return {
      pinecone,
      index,
    };
  } catch (error) {
    console.error('Error initializing Pinecone:', error.message);
    throw error;
  }
};
```

This configuration uses axios as a custom fetch implementation. In production, you might encounter environment-specific issues with the default fetch API—this pattern has proven reliable across different Node.js versions and deployment platforms.

#### src/utils/pineconeService.js

Now for the service layer. This handles the actual vector operations—generating embeddings and performing CRUD on Pinecone:

```javascript
/**
 * Pinecone Utility
 * Handles storing and retrieving data to and from Pinecone
 */
import axios from 'axios';
import { v4 as uuidv4 } from 'uuid';
import { initPinecone } from './pineconeConfig.js';

// OpenAI API for embeddings
const EMBEDDING_API = 'https://api.openai.com/v1/embeddings';
const EMBEDDING_MODEL = 'text-embedding-3-small';

// Generate embeddings using OpenAI API
export const generateEmbedding = async (text) => {
  try {
    const response = await axios.post(
      EMBEDDING_API,
      {
        input: text,
        model: EMBEDDING_MODEL,
      },
      {
        headers: {
          Authorization: `Bearer ${process.env.LLM_API_KEY}`,
          'Content-Type': 'application/json',
        },
      }
    );

    return response.data.data[0].embedding;
  } catch (error) {
    console.error('Error generating embedding:', error.message);
    throw error;
  }
};

// Store a record in Pinecone
export const storeRecord = async (event) => {
  try {
    const timestamp = event.timestamp || Date.now();
    const metadata = {
      text: event.text,
      timestamp: timestamp.toString(),
    };

    const embedding = await generateEmbedding(event.text);
    const { index } = await initPinecone();
    const id = event.id || uuidv4();

    const record = {
      id,
      values: embedding,
      metadata,
    };

    await index.upsert([record]);
    console.log(`Record stored with ID: ${id}`);
    return id;
  } catch (error) {
    if (error.response) {
      console.error('Upsert error:', error.response.data);
    }
    throw error;
  }
};

// Query relevant records based on a user query
export const queryRecords = async (query, options = {}) => {
  try {
    const queryEmbedding = await generateEmbedding(query);
    const { index } = await initPinecone();

    let filter = {}; // Customize this if needed

    const queryResponse = await index.query({
      vector: queryEmbedding,
      topK: options.limit || 5,
      includeMetadata: true,
      filter: Object.keys(filter).length > 0 ? filter : undefined,
    });

    return queryResponse.matches.map((match) => ({
      id: match.id,
      text: match.metadata.text,
      timestamp: match.metadata.timestamp,
      similarity: match.score,
    }));
  } catch (error) {
    if (error.response) {
      console.error('Query error:', error.response.data);
    }
    throw error;
  }
};

// Delete a record from Pinecone
export const deleteRecord = async (id) => {
  try {
    const { index } = await initPinecone();
    await index.deleteOne(id);
    console.log(`Record deleted with ID: ${id}`);
    return true;
  } catch (error) {
    console.error('Error deleting record:', error.message);
    throw error;
  }
};

// Clear all records from Pinecone
export const clearAllRecords = async () => {
  try {
    const { index } = await initPinecone();
    await index.deleteAll();
    console.log('All records cleared');
    return true;
  } catch (error) {
    console.error('Error clearing records:', error.message);
    throw error;
  }
};
```

#### src/routes/pineconeRouter.js

The router exposes HTTP endpoints for managing your knowledge base. You'll use these to populate your vector database with domain-specific information.

**⚠️ Security Warning:** These routes directly modify your database. In production, add proper authentication middleware before deploying. Never expose write operations without auth.

```javascript
/**
 * Pinecone Router
 * Routes for interacting with the Pinecone database through pineconeService
 */
import express from 'express';
import {
  storeRecord,
  queryRecords,
  deleteRecord,
  clearAllRecords,
  generateEmbedding,
} from '../utils/pineconeService.js';

const router = express.Router();

// Store a new record in Pinecone
router.post('/store', async (req, res) => {
  try {
    const record = req.body;

    if (!record || !record.text) {
      return res.status(400).json({ error: 'Missing required fields' });
    }

    const id = await storeRecord(record);
    res.status(201).json({ success: true, id });
  } catch (error) {
    console.error('Error in store endpoint:', error.message);
    res.status(500).json({ error: error.message });
  }
});

// Query records from Pinecone based on semantic similarity
router.post('/query', async (req, res) => {
  try {
    const { query, options } = req.body;

    if (!query) {
      return res.status(400).json({ error: 'Query is required' });
    }

    const results = await queryRecords(query, options || {});
    res.json(results);
  } catch (error) {
    console.error('Error in query endpoint:', error.message);
    res.status(500).json({ error: error.message });
  }
});

// Delete a record from Pinecone by ID
router.delete('/:id', async (req, res) => {
  try {
    const id = req.params.id;
    await deleteRecord(id);
    res.json({ success: true, message: `Record ${id} deleted successfully` });
  } catch (error) {
    console.error('Error in delete endpoint:', error.message);
    res.status(500).json({ error: error.message });
  }
});

// Clear all records from Pinecone (dangerous operation)
router.delete('/clear/all', async (req, res) => {
  try {
    await clearAllRecords();
    res.json({ success: true, message: 'All records cleared successfully' });
  } catch (error) {
    console.error('Error in clear all endpoint:', error.message);
    res.status(500).json({ error: error.message });
  }
});

// Generate embeddings for text (utility endpoint)
router.post('/embed', async (req, res) => {
  try {
    const { text } = req.body;

    if (!text) {
      return res.status(400).json({ error: 'Text is required' });
    }

    const embedding = await generateEmbedding(text);
    res.json({ embedding });
  } catch (error) {
    console.error('Error in embed endpoint:', error.message);
    res.status(500).json({ error: error.message });
  }
});

export default router;
```

With these endpoints live, you can now manage your knowledge base programmatically. For example, you might batch-import product documentation, ingest customer support tickets, or sync data from your CMS.

## Implement the RAG-Enhanced LLM Proxy

Now for the core innovation: a chat completions endpoint that intelligently augments LLM requests with relevant context from Pinecone. This is where retrieval meets generation.

When Agora's Conversational AI Engine calls this endpoint, we'll intercept the request, search our vector database for relevant information, inject that context into the conversation, and then forward it to OpenAI. The user gets an answer grounded in your specific knowledge base.

#### src/routes/chatCompletionRouter.js

```javascript
/**
 * LLM Proxy Route
 * Acts as a middleware between our application and LLM API
 * Implements RAG (Retrieval-Augmented Generation) using Pinecone
 */
import express from 'express';
import axios from 'axios';
import { queryRecords } from '../utils/pineconeService.js';

const router = express.Router();

// OpenAI API endpoint
const LLM_API_URL = 'https://api.openai.com/v1/chat/completions';
const llmApiKey = process.env.LLM_API_KEY;

/**
 * POST /chat/completions
 * Proxies requests to LLM API
 * Logs the request and forwards it to the API
 */
router.post('/', async (req, res) => {
  try {
    // Check request headers to make sure token matches your LLM API key
    const authHeader = req.headers.authorization || '';
    const token = authHeader.replace('Bearer ', '');

    if (!llmApiKey || !token || token !== llmApiKey) {
      return res.status(403).json({ error: 'Invalid or missing token' });
    }

    const {
      messages,
      model = 'gpt-4o-mini',
      stream = false,
      channel = '',
      userId = '',
      appId = '',
      queryRag = false,
    } = req.body;

    const payload = {
      messages,
      model,
      stream,
    };

    // Query RAG if enabled
    if (queryRag) {
      const lastMessage = messages[messages.length - 1];
      const userQuery = lastMessage.content;

      try {
        const relevantRecords = await queryRecords(userQuery, { limit: 5 });

        let systemContextMessage;

        if (relevantRecords.length > 0) {
          relevantRecords.sort((a, b) => {
            const aTime = parseInt(a.timestamp, 10);
            const bTime = parseInt(b.timestamp, 10);
            return aTime - bTime;
          });

          let contextText =
            'Here are some records from the database that may help answer your query:\n\n';
          relevantRecords.forEach((record) => {
            contextText += `- ${record.text}\n`;
          });

          systemContextMessage = {
            role: 'system',
            content:
              contextText +
              "\nUse the above information to answer the user's question. " +
              "If you don't have enough information to answer completely, acknowledge what you know and what you don't know.",
          };
        } else {
          systemContextMessage = {
            role: 'system',
            content:
              `We were not able to find information in our database concerning this user's query: "${userQuery}". ` +
              "Try to answer if you know the answer; otherwise explain that you don't have that information.",
          };
        }

        messages.splice(messages.length - 1, 0, systemContextMessage);
        console.log('Added context to messages');
      } catch (error) {
        console.error('Error retrieving records:', error.message);
        console.log('Proceeding without context due to error');
      }
    }

    if (stream) {
      const llmResponse = await axios({
        method: 'post',
        url: LLM_API_URL,
        data: payload,
        headers: {
          Authorization: `Bearer ${llmApiKey}`,
          'Content-Type': 'application/json',
        },
        responseType: 'stream',
      });

      res.setHeader('Content-Type', 'text/event-stream');
      res.setHeader('Cache-Control', 'no-cache');
      res.setHeader('Connection', 'keep-alive');

      llmResponse.data.on('data', (chunk) => {
        res.write(chunk.toString());
      });

      llmResponse.data.on('end', () => {
        res.end();
      });

      llmResponse.data.on('error', (err) => {
        console.error('Stream error:', err);
        if (!res.headersSent) {
          res.status(500).json({ error: 'Stream error' });
        }
      });
    } else {
      const llmResponse = await axios.post(LLM_API_URL, payload, {
        headers: {
          Authorization: `Bearer ${llmApiKey}`,
          'Content-Type': 'application/json',
        },
      });

      return res.status(200).json(llmResponse.data);
    }
  } catch (error) {
    console.error('LLM Proxy Error:');

    if (error.response) {
      return res.status(error.response.status).json({
        error: error.response.data.error || 'Error from LLM API',
      });
    } else if (error.request) {
      return res
        .status(500)
        .json({ error: 'No response received from LLM API' });
    } else {
      return res
        .status(500)
        .json({ error: error.message || 'Unknown error occurred' });
    }
  }
});

export default router;
```

### How the RAG Pipeline Works

The retrieval augmentation activates when you pass `queryRag: true` in the `properties.llm.params` object when [starting a conversational AI agent](https://docs.agora.io/en/conversational-ai/rest-api/join). Let me break down the retrieval flow:

**Step 1: Extract the user's query**

We grab the most recent message from the conversation:

```javascript
const lastMessage = messages[messages.length - 1];
const userQuery = lastMessage.content;
```

**Step 2: Semantic search**

We convert the query to an embedding and search Pinecone for the 5 most relevant records:

```javascript
const relevantRecords = await queryRecords(userQuery, { limit: 5 });
```

**Step 3: Context injection**

We sort records chronologically and inject them as a system message. This gives the LLM specific information to work with:

```javascript
let systemContextMessage;

if (relevantRecords.length > 0) {
  relevantRecords.sort((a, b) => {
    const aTime = parseInt(a.timestamp, 10);
    const bTime = parseInt(b.timestamp, 10);
    return aTime - bTime;
  });

  let contextText =
    'Here are some records from the database that may help answer your query:\n\n';
  relevantRecords.forEach((record) => {
    contextText += `- ${record.text}\n`;
  });

  systemContextMessage = {
    role: 'system',
    content:
      contextText +
      "\nUse the above information to answer the user's question. " +
      "If you don't have enough information to answer completely, acknowledge what you know and what you don't know.",
  };
} else {
  systemContextMessage = {
    role: 'system',
    content:
      `We were not able to find information in our database concerning this user's query: "${userQuery}". ` +
      "Try to answer if you know the answer; otherwise explain that you don't have that information.",
  };
}
```

**Step 4: Message array manipulation**

Finally, we inject the context right before the user's message. This positioning is intentional—it ensures the LLM sees the retrieved context immediately before the question it's supposed to answer:

```javascript
messages.splice(messages.length - 1, 0, systemContextMessage);
```

The result? The LLM responds with information grounded in your knowledge base, not hallucinated from its training data. When no relevant records are found, we explicitly tell the model—this reduces confident-but-wrong answers.

## What You've Built

You now have a production-ready RAG architecture that bridges Agora's real-time voice capabilities with Pinecone's semantic search. This isn't just a demo—it's a foundation you can build on.

Your system can:

- **Retrieve in real time** – semantic search through your knowledge base in milliseconds
- **Ground responses** – LLM answers based on your data, not hallucinations
- **Scale effortlessly** – Pinecone handles millions of vectors, Agora handles global voice infrastructure
- **Update continuously** – add new information without retraining models

### Taking This Further

The architecture we've built is deliberately extensible. Here's what I'd explore next:

**Immediate improvements:**

- Add authentication to your Pinecone routes (JWT, API keys, or OAuth)
- Implement conversation memory—store chat history in Pinecone for multi-turn context
- Set up automated data pipelines to keep your knowledge base current

**Advanced features:**

- User-specific personalization (store user preferences as vectors)
- Hybrid search (combine vector similarity with metadata filters)
- Citation tracking (return source IDs so users can verify information)
- A/B testing different retrieval strategies (vary topK, similarity thresholds, reranking)

**Production deployment:**

- Add monitoring (track retrieval quality, latency, token usage)
- Implement rate limiting and cost controls
- Set up CI/CD for seamless updates

### Deploying to Render

I recommend Render for rapid deployment—it's developer-friendly, has a generous free tier, and handles the infrastructure complexity so you can focus on your application.

**Quick deployment steps:**

1. Push your code to GitHub, GitLab, or Bitbucket
2. Create a new Web Service in the [Render Dashboard](https://dashboard.render.com/)
3. Connect your repository—Render auto-detects Node.js and suggests build commands
4. Add your environment variables in the Render dashboard (the same `.env` variables)
5. Deploy—Render will build and host your service with a public URL

Your service auto-deploys on every push to your main branch. For manual control, install the [Render CLI](https://render.com/docs/cli) to trigger deploys, view logs, and manage services from your terminal:

```bash
# View real-time logs
render logs

# Restart your service
render restart

# Run a one-off job
render run node scripts/seed-pinecone.js
```

Once deployed, update your Agora Conversational AI configuration to point at your Render URL. You'll have a production RAG system handling real-time voice interactions backed by semantic search.

**Pro tip:** Enable Render's "Auto-Deploy" for staging branches and set up preview environments for testing new RAG strategies before they hit production.

---

### Resources

- [Agora Conversational AI Documentation](https://docs.agora.io/en/conversational-ai/overview/product-overview)
- [Pinecone Documentation](https://docs.pinecone.io)
- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)

The future of conversational AI is contextual, grounded, and real-time. You've just built it.
