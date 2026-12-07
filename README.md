# 🛒 RetailEye: Shelf Gap Detection and Restocking Agent

RetailEye finds empty slots on a retail shelf photo and plans how to restock them. An **OpenCV pipeline** locates the shelves and the gaps, **Gemini** names the product that is most likely missing, and a **Gemini function-calling agent** decides whether to pull stock from the backroom or raise a purchase order.

> 🏗️ This is a hackathon prototype: inventory, pick tickets and purchase orders come from a mock JSON database, not a real store system.

## 🔍 How a scan works

1. 📸 **Upload** a shelf photo in the web app.
2. 👁️ **OpenCV pipeline** (`retaileye/retaileye/cv_pipeline`, served by `cv_service.py`):
    1. Resize to 1280×720, convert to greyscale, Gaussian blur.
    2. **Canny** edges and a probabilistic **Hough transform** find near-horizontal shelf edges; near-duplicate lines are merged.
    3. **Perspective correction** maps the shelf area onto the frame, then shelf edges are detected again in the corrected image.
    4. Each shelf strip is thresholded with **Otsu's method**; product contours are found, and a gap is any space between neighbouring products wider than half the median product width.
    5. **ORB feature matching** guesses the SKU beside each gap, if reference product photos are provided in `retaileye/retaileye/planogram/<SKU_ID>.jpg`.
    6. Gaps are drawn onto the image and returned as JSON (shelf level, position and width in cm, SKU, confidence).
3. 🏷️ **Gemini labels the missing products.** Without reference photos, OpenCV knows *where* a gap is but not *what* is missing, so the app sends the gap positions and the store's SKU list to Gemini (`gemini-3-flash-preview`) to name each one.
4. 🔁 **Fallback:** if the OpenCV service is not running or finds no shelves, Gemini vision detects the gaps directly. The results panel shows which path was used.
5. 🤖 **Restocking agent:** a Gemini chat session with 4 function-calling tools (`query_inventory_database`, `generate_pick_ticket`, `generate_purchase_order`, `update_compliance_score`) processes each gap; the tools run on the Express server against `database/mock_inventory.json`.

## ⚠️ Limits

- Position and width in cm assume a fixed scale (`GSD_CM_PER_PIXEL = 0.1`); there is no camera calibration.
- Perspective correction uses the bounding box of the detected shelf edges, so it corrects scale and offset but not strong skew.
- Gap detection assumes products are brighter than the empty back wall. Dark products or busy backgrounds will cause misses.
- The "Arize Monitoring" chart in the UI shows demo data.
- The Gemini API key is read in browser-side code, which is fine for a local demo but not for a public deployment.

## 🛠️ Tech stack

- 👁️ **Computer vision:** Python, OpenCV, NumPy, FastAPI (`cv_service.py`)
- 🌐 **Web app:** React, Vite, Tailwind CSS, Express + Multer (`server.ts`), TypeScript
- ✨ **AI:** Google GenAI SDK (Gemini), JSON responses and function calling

## 🚀 Running it

Two processes: the Python CV service and the web app.

```bash
# 1. OpenCV service (port 8001)
cd retaileye/retaileye
pip install -r ../requirements.txt
uvicorn cv_service:app --port 8001

# 2. Web app (port 3000), in a second terminal
cd retaileye
npm install
echo "GEMINI_API_KEY=your_key_here" > .env   # never commit this file
npm run dev
```

Set `CV_SERVICE_URL` if the CV service runs somewhere other than `http://localhost:8001`.

## 🧪 Tests

The pipeline has tests that build synthetic shelf images with known empty slots:

```bash
cd retaileye/retaileye
python -m pytest tests -q
```

They check that every missing product is found at the right position, that a full shelf reports no gaps, and that an image with no shelves does not crash.

## 📄 License

MIT
