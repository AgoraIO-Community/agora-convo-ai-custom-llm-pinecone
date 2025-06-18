# Building a RAG-Powered AI for Agora Conversational AI with Pinecone and Node.js

In the evolving landscape of Conversational AI, the ability to generate accurate, relevant, and context-aware responses is becoming a critical differentiator. Traditional large language models (LLMs) excel at general conversation but often struggle with domain-specific knowledge or staying current with frequently updated information. This is where **Retrieval-Augmented Generation (RAG)** shines.

RAG enhances LLMs by augmenting their generative capabilities with real-time retrieval of external information. Rather than relying solely on pre-trained weights, RAG systems dynamically fetch context from a knowledge base—improving both relevance and accuracy. When combined with a high-performance vector database like **Pinecone**, RAG becomes a scalable, production-ready solution.

At the same time, **Agora’s Conversational AI Engine** enables real-time, voice-driven interactions powered by low-latency audio and robust AI pipelines. By integrating Pinecone-powered RAG into an Agora agent, developers can create conversational experiences that are:

- Deeply contextual
- Always up-to-date
- Fast and responsive in real time

Whether you're building a smart assistant for a sports app, a customer support agent, or a real-time shopping assistant, this guide will walk you through the process of integrating **Pinecone RAG** into your **Agora Conversational AI** workflow.

## Prerequisites

- [An Agora Account](https://www.agora.io/en/signup/) - The first 10K minutes each month are free
- Conversational AI Service activated on your AppID
- A Pinecone Account
- An OpenAI Account
- Node.js (v18+)
- Nodemon
- A basic understanding of Node.js and Express.js

## Project Setup

Let's start by creating a new Express project:\

```
mkdir agora-convo-ai-pinecone
cd agora-convo-ai-pinecone
npm init -y
```

Install the required dependencies:\
`npm install express @pinecone-database/pinecone dotenv cors axios uuid`

As we go through this guide, you'll have to create new files in specific directories. So, before we start let's create these new directories.

Modify the 'scripts' section of your package.json:

```
"scripts": {
  "start": "node server.js",
  "dev": "nodemon server.js"
}
```

In your project root directory, create the src/routes/ and src/utils/ directories and files, also add the .env file:

```
mkdir -p src/routes src/utils
touch .env server.js src/routes/chatCompletionRouter.js src/routes/pineconeRouter.js  src/utils/pineconeConfig.js src/utils/pineconeService.js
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

### Add Environment Variables

Here are a list of the environment variables you will need to add to your `.env` file:

```
# LLM API (OpenAI by default)
LLM_API_KEY=your_llm_api_key

# Pinecone Configuration
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_ENVIRONMENT=your_pinecone_environment
PINECONE_INDEX_NAME=your_pinecone_index_name

# Server Configuration
PORT=3000
```

### Setup Express App

In your server.js, create an Express application

```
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
app.use('/chat/completions', chatCompletionRouter);
app.use('/rag/pinecone', pineconeRouter);

// Start the server
app.listen(PORT, () => {
  console.log(`Server is running on port ${PORT}`);
});
```

Now we are ready to start our server:

```
npm run dev
```

## Create Pinecone CRUD Service

We need to create standard CRUD functionality to interact with our Pinecone index. The following code will serve as sample code for you to begin with. You will need to modify it based on your necessary schema. For further information on Pinecone, refer to their [documentation](https://docs.pinecone.io/guides/get-started/quickstart)

#### src/utils/pinconeConfig.js

```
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
      index
    };
  } catch (error) {
    console.error('Error initializing Pinecone:', error.message);
    throw error;
  }
};
```

#### src/utils/pineconeService.js

```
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
        model: EMBEDDING_MODEL
      },
      {
        headers: {
          'Authorization': `Bearer ${process.env.LLM_API_KEY}`,
          'Content-Type': 'application/json'
        }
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
      metadata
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
      filter: Object.keys(filter).length > 0 ? filter : undefined
    });

    return queryResponse.matches.map(match => ({
      id: match.id,
      text: match.metadata.text,
      timestamp: match.metadata.timestamp,
      similarity: match.score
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

**Important Note –** This assumes you will add you own version of authentication to these routes to interact with your database

```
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
  generateEmbedding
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

You will now be able to perform CRUD calls to your Pinecone index.

## Create Chat Completions Endpoint

Next we will be adding the route that Agora's Conversational AI Engine will make requests to when a user interacts with your application.

#### src/routes/chatCompletionRouter.js

```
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
    const authHeader = req.headers.authorization || ''
    const token = authHeader.replace('Bearer ', '')

    if (!llmApiKey || !token || token !== llmApiKey) {
      return res.status(403).json({ error: 'Invalid or missing token' })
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
      stream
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

          let contextText = "Here are some records from the database that may help answer your query:\n\n";
          relevantRecords.forEach(record => {
            contextText += `- ${record.text}\n`;
          });

          systemContextMessage = {
            role: 'system',
            content:
              contextText +
              "\nUse the above information to answer the user's question. " +
              "If you don't have enough information to answer completely, acknowledge what you know and what you don't know."
          };
        } else {
          systemContextMessage = {
            role: 'system',
            content:
              `We were not able to find information in our database concerning this user's query: "${userQuery}". ` +
              "Try to answer if you know the answer; otherwise explain that you don't have that information."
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
          'Authorization': `Bearer ${llmApiKey}`,
          'Content-Type': 'application/json'
        },
        responseType: 'stream'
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
          'Authorization': `Bearer ${llmApiKey}`,
          'Content-Type': 'application/json'
        }
      });

      return res.status(200).json(llmResponse.data);
    }
  } catch (error) {
    console.error('LLM Proxy Error:');

    if (error.response) {
      return res.status(error.response.status).json({
        error: error.response.data.error || 'Error from LLM API'
      });
    } else if (error.request) {
      return res.status(500).json({ error: 'No response received from LLM API' });
    } else {
      return res.status(500).json({ error: error.message || 'Unknown error occurred' });
    }
  }
});

export default router;
```

The RAG magic happens when the `queryRag` parameter is passed in the `properties.llm.params` object of your RESTful API call to [start a conversational AI agent](https://docs.agora.io/en/conversational-ai/rest-api/join). Lets break down how this works.

We first filter down the messages array to get the latest message:

```
const lastMessage = messages[messages.length - 1];
const userQuery = lastMessage.content;
```

Then we query our pineconeService to perform a semantic search and get all relevant records.

```
const relevantRecords = await queryRecords(userQuery, { limit: 5 });
```

Then we sort the records by timestamp and add them to the current context (if no records we found, inform the LLM of that too):

```
let systemContextMessage;

if (relevantRecords.length > 0) {
  relevantRecords.sort((a, b) => {
    const aTime = parseInt(a.timestamp, 10);
    const bTime = parseInt(b.timestamp, 10);
    return aTime - bTime;
  });

  let contextText = "Here are some records from the database that may help answer your query:\n\n";
  relevantRecords.forEach(record => {
    contextText += `- ${record.text}\n`;
  });

  systemContextMessage = {
    role: 'system',
    content:
      contextText +
      "\nUse the above information to answer the user's question. " +
      "If you don't have enough information to answer completely, acknowledge what you know and what you don't know."
  };
} else {
  systemContextMessage = {
    role: 'system',
    content:
      `We were not able to find information in our database concerning this user's query: "${userQuery}". ` +
      "Try to answer if you know the answer; otherwise explain that you don't have that information."
  };
}
```

Finally we insert the next messages into the current context, just before the latest message:

```
messages.splice(messages.length - 1, 0, systemContextMessage);
```

## Next Steps

By completing this guide, you’ve built a fully functional Conversational AI backend that combines the real-time voice capabilities of **Agora** with the contextual intelligence of **RAG using Pinecone**. Your AI agent is now able to:

- Understand user queries in real time
- Search a vectorized knowledge base for relevant context
- Inject that context into prompts for more accurate, grounded responses
- Stream or deliver responses back through the Agora channel

### From here, you can:

- Connect your RAG-enhanced backend to a live Agora Conversational AI Agent
- Automate population of your Pinecone index with data from docs, APIs, or user inputs
- Experiment with multi-turn memory, user personalization, and feedback loops
- Deploy your server to the cloud (e.g., Render, Heroku, or your own infra)

### Deploying to Render

Render is a modern cloud hosting platform designed to help developers deploy, run and scale web apps, APIs and static sites with ease, all with a free tier available.

For this project, you will login into the [Render Dashboard](https://dashboard.render.com/) and create a web service. It is designed to hook directly into your git project (GitHub, Bitbucket, GitLab) and deploy automatically from branch updates. You can also install the [Render CLI](https://render.com/docs/cli) to interact via your command line.

**Note: While you still need to set up your services through the Render dashboard, you can use the CLI to trigger deploys, restarts and one-off jobs, as well as opening sessions in your database and view srevice logs.**

Once hosted, you can begin making requests to your hosted Agora Conversational AI custom LLM with Pinecone integration!

For more ideas and support, explore the [Agora Conversational AI documentation](https://docs.agora.io/en/conversational-ai/overview/product-overview) .

---
