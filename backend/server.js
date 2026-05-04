// server.js
require("dotenv").config();

const express = require("express");
const cors = require("cors");
const multer = require("multer");
const fs = require("fs").promises;
const path = require("path");


// Gemini SDK
const { GoogleGenerativeAI } = require("@google/generative-ai");

const app = express();
const PORT = process.env.PORT || 3000;

// ================ BASIC MIDDLEWARE ================
app.use(cors());
app.use(express.json());

// Multer: IN-MEMORY storage (no files saved to disk)
const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: 20 * 1024 * 1024, // 20MB max (Gemini inline limit)
  },
});

// ================ GEMINI SETUP ====================
const GEMINI_API_KEY = process.env.GEMINI_API_KEY;
if (!GEMINI_API_KEY) {
  console.warn(
    "⚠️ GEMINI_API_KEY not set. Please add it in your .env file."
  );
}

const genAI = new GoogleGenerativeAI(GEMINI_API_KEY);

// You can use same model for both STT + parsing
const GEMINI_MODEL = "gemini-2.5-flash"; // or "gemini-1.5-flash"

// ================ INVENTORY FILE SETUP ============
const INVENTORY_FILE = path.join(__dirname, "inventory.json");

// Ensure inventory.json exists with default structure
async function ensureInventoryFile() {
  try {
    await fs.access(INVENTORY_FILE);
    // exists
  } catch (err) {
    const defaultInventory = { products: {} };
    await fs.writeFile(
      INVENTORY_FILE,
      JSON.stringify(defaultInventory, null, 2),
      "utf-8"
    );
    console.log("Created new inventory.json with default structure");
  }
}

async function readInventory() {
  await ensureInventoryFile();
  const data = await fs.readFile(INVENTORY_FILE, "utf-8");
  return JSON.parse(data);
}

async function writeInventory(inventory) {
  await fs.writeFile(
    INVENTORY_FILE,
    JSON.stringify(inventory, null, 2),
    "utf-8"
  );
}

function getCurrentTimestamp() {
  const now = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  const year = now.getFullYear();
  const month = pad(now.getMonth() + 1);
  const day = pad(now.getDate());
  const hours = pad(now.getHours());
  const minutes = pad(now.getMinutes());
  const seconds = pad(now.getSeconds());

  return `${year}-${month}-${day} ${hours}:${minutes}:${seconds}`;
}

// ================ INVENTORY LOGIC =================
async function updateProductInventory(action, productName, quantity) {
  if (!["add", "remove"].includes(action)) {
    return { success: false, message: "Invalid action. Use 'add' or 'remove'." };
  }

  if (!Number.isInteger(quantity) || quantity <= 0) {
    return { success: false, message: "Quantity must be a positive integer." };
  }

  const inventory = await readInventory();
  if (!inventory.products) {
    inventory.products = {};
  }

  const key = productName.toLowerCase();

  if (!inventory.products[key]) {
    inventory.products[key] = {
      current_qty: 0,
      history: [],
    };
  }

  const product = inventory.products[key];
  const change = action === "add" ? quantity : -quantity;

  if (action === "remove" && product.current_qty + change < 0) {
    return {
      success: false,
      message: `Cannot remove ${quantity} from '${key}'. Only ${product.current_qty} in stock.`,
      products: inventory.products,
    };
  }

  product.current_qty += change;

  product.history.push({
    timestamp: getCurrentTimestamp(),
    change: change,
  });

  await writeInventory(inventory);

  return {
    success: true,
    message:
      (action === "add" ? "Added " : "Removed ") +
      `${quantity} ${key}. Current quantity: ${product.current_qty}.`,
    product_key: key,
    product: product,
    products: inventory.products,
  };
}

// ================ AI HELPERS ======================

/**
 * Real Speech-to-Text using Gemini from an in-memory buffer.
 * Supports any language Gemini can understand.
 *
 * @param {Buffer} buffer - audio bytes
 * @param {string} mimeType - e.g. "audio/mpeg", "audio/wav", "audio/webm"
 * @returns {Promise<string>} transcript
 */
async function transcribeAudio(buffer, mimeType) {
  if (!GEMINI_API_KEY) {
    throw new Error("GEMINI_API_KEY is not configured");
  }

  const model = genAI.getGenerativeModel({ model: GEMINI_MODEL });

  const base64Audio = buffer.toString("base64");
  const audioPart = {
    inlineData: {
      data: base64Audio,
      mimeType: mimeType || "audio/mpeg",
    },
  };

  const prompt =
    "Generate a clean transcript of this speech. " +
    "Return only the words spoken, no labels, no explanations.";

  const result = await model.generateContent([
    { text: prompt },
    audioPart,
  ]);

  const response = result.response;
  const transcript = response.text().trim();
  return transcript;
}

/**
 * Use Gemini to parse a natural-language command (any language)
 * into inventory action metadata.
 *
 * Expected JSON shape:
 * {
 *   "intent": "update_inventory" | "none",
 *   "action": "add" | "remove" | null,
 *   "quantity": number | null,
 *   "product": string | null,
 *   "valid": boolean,
 *   "reason": string
 * }
 */
async function parseCommandWithGemini(text) {
  if (!GEMINI_API_KEY) {
    throw new Error("GEMINI_API_KEY is not configured");
  }

  const model = genAI.getGenerativeModel({ model: GEMINI_MODEL });

  const prompt = `
You are an inventory command parser for a store.

The user can speak in ANY LANGUAGE or style. Your job is to understand if
they are trying to ADD or REMOVE a QUANTITY of some ITEM from inventory.

Examples (just for your understanding, don't repeat them):

- "add 10 apples"
- "please remove 5 पानी की बोतलें" (Hindi for water bottles)
- "10 चॉकलेट्स जोड़ो" (Hindi for "add 10 chocolates")
- "subtract 3 pens"
- "20 bananas ko add kar do"
- "I want to add five tesla cars"

If the user is clearly asking to add/remove quantity of a product:
  - intent = "update_inventory"
  - action = "add" or "remove"
  - quantity = integer (convert words like "five" to 5)
  - product = short item key in English snake_case (no spaces, all lowercase).
    Examples: "water_bottles", "tesla_cars", "dell_laptops", "bananas", "pens", "chocolates"

If you are NOT sure it's an inventory update request:
  - intent = "none"
  - action = null
  - quantity = null
  - product = null
  - valid = false

Return ONLY valid JSON. No extra text. Use this exact JSON shape:

{
  "intent": "update_inventory" | "none",
  "action": "add" | "remove" | null,
  "quantity": number | null,
  "product": string | null,
  "valid": boolean,
  "reason": string
}

User text:
"""${text}"""
`;

  const result = await model.generateContent(prompt);
  const response = result.response;
  const raw = response.text().trim();

  // Try to extract JSON from the response
  let jsonString = raw;
  const firstBrace = raw.indexOf("{");
  const lastBrace = raw.lastIndexOf("}");
  if (firstBrace !== -1 && lastBrace !== -1) {
    jsonString = raw.slice(firstBrace, lastBrace + 1);
  }

  let parsed;
  try {
    parsed = JSON.parse(jsonString);
  } catch (err) {
    console.error("Failed to parse JSON from Gemini:", raw);
    return {
      intent: "none",
      action: null,
      quantity: null,
      product: null,
      valid: false,
      reason: "Gemini response was not valid JSON",
      _raw: raw,
    };
  }

  // Ensure some defaults in case Gemini misses fields
  return {
    intent: parsed.intent || "none",
    action: parsed.action || null,
    quantity:
      typeof parsed.quantity === "number" && !isNaN(parsed.quantity)
        ? parsed.quantity
        : null,
    product: parsed.product || null,
    valid: Boolean(parsed.valid),
    reason: parsed.reason || "",
  };
}

// ================ OCR HELPER ======================
// ================ GEMINI VISION OCR =================
async function extractTextFromImageGemini(buffer, mimeType) {
  if (!GEMINI_API_KEY) {
    throw new Error("GEMINI_API_KEY not configured");
  }

  const model = genAI.getGenerativeModel({ model: GEMINI_MODEL });

  const base64Image = buffer.toString("base64");

  const imagePart = {
    inlineData: {
      data: base64Image,
      mimeType: mimeType || "image/jpeg",
    },
  };

  const prompt = `
Read all visible text from this image of a carton box or inventory label.

Return ONLY the extracted text.
Do not explain.
Do not summarize.
Just output the text exactly.
`;

  const result = await model.generateContent([
    { text: prompt },
    imagePart,
  ]);

  const text = result.response.text().trim();
  console.log("Gemini OCR TEXT:", text);

  return text;
}



// ================ ROUTES =========================

// Health
app.get("/", (req, res) => {
  res.send("Inventory voice backend (Gemini-powered) up and running ✅");
});

// Get full inventory
app.get("/inventory", async (req, res) => {
  try {
    const inventory = await readInventory();
    res.json({
      success: true,
      products: inventory.products || {},
    });
  } catch (err) {
    console.error("Error reading inventory:", err);
    res.status(500).json({
      success: false,
      message: "Error reading inventory",
    });
  }
});

// Get single product
app.get("/inventory/:product", async (req, res) => {
  try {
    const inventory = await readInventory();
    const key = req.params.product.toLowerCase();
    const product = inventory.products ? inventory.products[key] : null;

    if (!product) {
      return res.status(404).json({
        success: false,
        message: `Product '${key}' not found`,
      });
    }

    res.json({
      success: true,
      product_key: key,
      product,
    });
  } catch (err) {
    console.error("Error reading product:", err);
    res.status(500).json({
      success: false,
      message: "Error reading product",
    });
  }
});

// Main voice endpoint: audio in memory, no disk
// POST /voice-command  (form-data: audio=<file>)
app.post("/voice-command", upload.single("audio"), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({
        success: false,
        message: "No audio file uploaded. Use field name 'audio'.",
      });
    }

    const { buffer, mimetype, originalname, size } = req.file;
    console.log(
      `Received audio: ${originalname} (${size} bytes, ${mimetype})`
    );

    // 1. Speech-to-text using Gemini (any language)
    const transcript = await transcribeAudio(buffer, mimetype);
    console.log("Transcript:", transcript);

    // 2. Parse command using Gemini
    const parsed = await parseCommandWithGemini(transcript);
    console.log("Parsed:", parsed);

    if (!parsed.valid || parsed.intent !== "update_inventory") {
      return res.json({
        success: false,
        transcript,
        parsed,
        message:
          "This does not look like a valid inventory add/remove command.",
      });
    }

    // 3. Update inventory
    const result = await updateProductInventory(
      parsed.action,
      parsed.product,
      parsed.quantity
    );

    if (!result.success) {
      return res.status(400).json({
        ...result,
        transcript,
        parsed,
      });
    }

    return res.json({
      success: true,
      transcript,
      parsed,
      message: result.message,
      product_key: result.product_key,
      product: result.product,
      products: result.products,
    });
  } catch (err) {
    console.error("Error in /voice-command:", err);
    res.status(500).json({
      success: false,
      message: "Server error processing voice command",
    });
  }
});


// ============ OCR TEXT PARSER (FORCE ADD MODE) ============
function parseOCRTextDirect(text) {
  if (!text) return null;

  // Example text:
  // Milk Bottles - 5
  // RICE PACKETS 20

  const cleaned = text.replace(/\n/g, " ").toLowerCase();

  // find number
  const numberMatch = cleaned.match(/(\d+)/);
  if (!numberMatch) return null;

  const quantity = parseInt(numberMatch[1]);

  // remove number and symbols to get product
  let product = cleaned
    .replace(/(\d+)/, "")
    .replace(/[-:]/g, "")
    .trim();

  // convert to snake_case
  product = product.replace(/\s+/g, "_");

  if (!product) return null;

  return {
    intent: "update_inventory",
    action: "add",
    quantity,
    product,
    valid: true,
    reason: "Parsed via OCR direct parser"
  };
}


// ================ OCR IMAGE COMMAND =================
// POST /ocr-command   (form-data: image=<file>)
app.post("/ocr-command", upload.single("image"), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({
        success: false,
        message: "No image uploaded. Use field name 'image'.",
      });
    }

    const { buffer, originalname } = req.file;
    console.log("Received image:", originalname);

    // 1️⃣ OCR extract text
    const ocrText = await extractTextFromImageGemini(buffer, req.file.mimetype);

    if (!ocrText || ocrText.trim().length === 0) {
      return res.json({
        success: false,
        message: "No readable text found in image.",
      });
    }

    // 🔥 USE DIRECT OCR PARSER
let parsed = parseOCRTextDirect(ocrText);

if (!parsed) {
  console.log("Fallback to Gemini parser...");
  parsed = await parseCommandWithGemini(ocrText);
}

console.log("Final Parsed OCR:", parsed);

if (!parsed || !parsed.quantity || !parsed.product) {
  return res.json({
    success: false,
    ocrText,
    parsed,
    message: "Could not detect product and quantity from image.",
  });
}


    // 3️⃣ Update inventory
    const result = await updateProductInventory(
      parsed.action,
      parsed.product,
      parsed.quantity
    );

    if (!result.success) {
      return res.status(400).json({
        ...result,
        ocrText,
        parsed,
      });
    }

    return res.json({
      success: true,
      ocrText,
      parsed,
      message: result.message,
      product_key: result.product_key,
      product: result.product,
      products: result.products,
    });

  } catch (err) {
    console.error("Error in /ocr-command:", err);
    res.status(500).json({
      success: false,
      message: "Server error processing OCR command",
    });
  }
});


// ================ START SERVER ====================
app.listen(PORT, async () => {
  await ensureInventoryFile();
  console.log(`Server running on http://localhost:${PORT}`);
});
