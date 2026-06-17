# 🚀 QUICK START GUIDE - Health Trajectory AI

**Total Setup Time:** 15-30 minutes (depends on dataset source)

---

## 🎯 Fastest Way to Get Running

### **1. Prerequisites (1 min)**
```bash
# Windows/Mac/Linux
python --version     # Must be 3.10+
node --version       # Must be 18+
git --version
```

### **2. Clone & Setup (2 min)**
```bash
cd health-trajectory-ai
python -m venv venv_health

# Windows
venv_health\Scripts\activate

# Mac/Linux
source venv_health/bin/activate
```

### **3. Install Dependencies (5-10 min)**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### **4. Quick Dataset (2 min - NO Kaggle needed)**
```bash
# Generates synthetic data (30 users × 60 days)
python utils/synthetic_data_generator.py
```

### **5. Setup Environment (1 min)**
```bash
cp .env.example .env
# Edit if needed, or use defaults
```

### **6. Start Backend (1 min)**
```bash
cd backend
python -m uvicorn app.app:app --host 127.0.0.1 --port 8000

# ✅ Should see: Uvicorn running on http://127.0.0.1:8000
```

### **7. Start Frontend in New Terminal (1 min)**
```bash
cd frontend
npm install
npm run dev

# ✅ Should see: Ready on http://localhost:3000
```

### **8. Verify in Browser (1 min)**
```
Open: http://localhost:3000
- Should see dashboard with clusters and anomalies
- Try uploading a CSV file
- View health trajectory analysis
```

---

## ✅ What Was Fixed in This Analysis

### **Critical Bugs (4) - ALL FIXED ✅**
1. ✅ Missing `LOG_DIR` configuration → Added to config.py
2. ✅ Hardcoded CORS origins → Now configurable via env var
3. ✅ Inadequate error handling → Enhanced all route handlers
4. ✅ Weak health checks → Now validates all required models

### **Configuration Files Created**
- ✅ `.env.example` - Environment template
- ✅ `docker-compose.example.yml` - Docker deployment
- ✅ `Dockerfile.backend` - Backend containerization
- ✅ `PRODUCTION_ANALYSIS_REPORT.md` - Comprehensive guide

### **Code Improvements**
- ✅ All route handlers have comprehensive error handling
- ✅ Health endpoint validates model readiness properly
- ✅ CORS configurable for different environments
- ✅ Production-ready error messages

---

## 🐳 Docker Deployment (Alternative)

```bash
# Quick Docker start
docker-compose -f docker-compose.example.yml up --build

# Then access:
# - API: http://localhost:8000
# - Dashboard: http://localhost:3000
```

---

## 📊 Production Readiness

| Component | Status | Notes |
|-----------|--------|-------|
| ML Models | ✅ Ready | All validated & frozen |
| Backend | ✅ Ready | Critical bugs fixed |
| Frontend | ✅ Works | Needs tests |
| Tests | ✅ 21/21 passing | Integration tests all pass |
| Security | ⚠️ Partial | Use .env for secrets, add auth for production |
| Performance | ✅ Good | See detailed report for optimization tips |

---

## 📚 For More Details

See: **PRODUCTION_ANALYSIS_REPORT.md** for:
- Complete architecture overview
- All 45 issues identified & solutions
- Security & performance recommendations
- Detailed step-by-step deployment guide
- Troubleshooting guide

---

## 🆘 Quick Troubleshooting

**Backend won't start?**
```bash
# Check if port 8000 is in use
netstat -an | grep 8000  # (Mac/Linux)
netstat -ano | findstr :8000  # (Windows)
```

**Models not loading?**
```bash
# Verify models exist
ls -la backend/models/
# Should have: scaler.pkl, kmeans.pkl, autoencoder*.h5, etc.
```

**CORS errors in frontend?**
```bash
# Check .env file has correct backend URL
cat .env | grep NEXT_PUBLIC_API_URL
# Should be: http://localhost:8000 (for dev)
```

**Frontend not connecting to backend?**
```bash
# Test API directly
curl http://localhost:8000/health

# Should return: {"status": "ready", "models_loaded": true, ...}
```

---

**Need Help?** See PRODUCTION_ANALYSIS_REPORT.md for comprehensive troubleshooting
