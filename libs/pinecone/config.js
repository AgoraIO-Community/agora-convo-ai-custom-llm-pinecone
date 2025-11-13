/**
 * Pinecone Configuration
 * Sets up and exports the Pinecone client as a singleton
 * Client is initialized once at server startup and reused for all requests
 */
const { Pinecone } = require('@pinecone-database/pinecone');

// Singleton instances - initialized once
let pineconeClient = null;
let pineconeIndex = null;

// Initialize Pinecone client and index
const initPinecone = async () => {
  try {
    // Check for required environment variables at initialization time
    // (not module load time, so dotenv has time to configure)
    if (!process.env.PINECONE_API_KEY) {
      throw new Error('PINECONE_API_KEY environment variable is required');
    }

    if (!process.env.PINECONE_INDEX_NAME) {
      throw new Error('PINECONE_INDEX_NAME environment variable is required');
    }

    // Create client only once
    if (!pineconeClient) {
      pineconeClient = new Pinecone({
        apiKey: process.env.PINECONE_API_KEY
      });
      console.log('Pinecone client initialized successfully');
    }

    // Get index only once
    if (!pineconeIndex) {
      pineconeIndex = pineconeClient.index(process.env.PINECONE_INDEX_NAME);

      // Verify connection to the index
      await pineconeIndex.describeIndexStats();
      console.log(`Connected to Pinecone index: ${process.env.PINECONE_INDEX_NAME}`);
    }

    return {
      pinecone: pineconeClient,
      index: pineconeIndex
    };
  } catch (error) {
    console.error('Error initializing Pinecone:', error.message);
    throw error;
  }
};

// Export a function that returns the memoized singleton instances
const getPineconeClient = async () => {
  if (!pineconeIndex) {
    await initPinecone();
  }
  return {
    pinecone: pineconeClient,
    index: pineconeIndex
  };
};

module.exports = {
  getPineconeClient,
  initPinecone // Also export for server startup
};
