import { useState, useRef, useEffect } from "react"
import axios from "axios"

const API = "http://localhost:8000"

const RISK_CONFIG = {
  high:   { color: "#ff6b6b", bg: "rgba(255,107,107,0.08)", border: "rgba(255,107,107,0.25)", icon: "🚨", label: "Consult a dermatologist immediately" },
  medium: { color: "#ffd93d", bg: "rgba(255,217,61,0.08)",  border: "rgba(255,217,61,0.25)",  icon: "⚡", label: "Monitor closely and review soon" },
  low:    { color: "#6bcb77", bg: "rgba(107,203,119,0.08)", border: "rgba(107,203,119,0.25)", icon: "✓",  label: "Likely benign — low concern" }
}

const CLASS_INFO = {
  "Melanoma":              { short: "MEL", color: "#ff6b6b" },
  "Melanocytic nevi":      { short: "NV",  color: "#6bcb77" },
  "Basal cell carcinoma":  { short: "BCC", color: "#ff6b6b" },
  "Actinic keratoses":     { short: "AK",  color: "#ffd93d" },
  "Benign keratosis":      { short: "BKL", color: "#6bcb77" },
  "Dermatofibroma":        { short: "DF",  color: "#6bcb77" },
  "Vascular lesions":      { short: "VL",  color: "#ffd93d" }
}

export default function App() {
  const [preview, setPreview]       = useState(null)
  const [file, setFile]             = useState(null)
  const [result, setResult]         = useState(null)
  const [loading, setLoading]       = useState(false)
  const [history, setHistory]       = useState([])
  const [isDragging, setIsDragging] = useState(false)
  const [showHeatmap, setShowHeatmap] = useState(false)
  const inputRef = useRef()

  useEffect(() => {
    axios.get(`${API}/history`).then(r => setHistory(r.data)).catch(() => {})
  }, [])

  const onFile = (f) => {
    if (!f) return
    setFile(f)
    setResult(null)
    setShowHeatmap(false)
    setPreview(URL.createObjectURL(f))
  }

  const onDrop = (e) => {
    e.preventDefault()
    setIsDragging(false)
    onFile(e.dataTransfer.files[0])
  }

  const submit = async () => {
    if (!file) return
    setLoading(true)
    const form = new FormData()
    form.append("file", file)
    try {
      const { data } = await axios.post(`${API}/predict`, form)
      setResult(data)
      const h = await axios.get(`${API}/history`)
      setHistory(h.data)
    } catch {
      alert("Make sure backend is running!")
    }
    setLoading(false)
  }

  const risk = result ? RISK_CONFIG[result.risk_level] : null

  return (
    <div style={{
      minHeight: "100vh",
      background: "#0d0d18",
      color: "#e2e8f0",
      fontFamily: "'Segoe UI', sans-serif"
    }}>

      {/* Top navbar */}
      <div style={{
        borderBottom: "1px solid rgba(255,255,255,0.06)",
        padding: "16px 32px",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        background: "rgba(255,255,255,0.02)"
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <div style={{
            width: 32, height: 32, borderRadius: 8,
            background: "linear-gradient(135deg, #6366f1, #8b5cf6)",
            display: "flex", alignItems: "center", justifyContent: "center",
            fontSize: 16
          }}>🔬</div>
          <div>
            <div style={{ fontSize: 14, fontWeight: 700, color: "#e2e8f0" }}>DermAI</div>
            <div style={{ fontSize: 10, color: "#4b5563", letterSpacing: "0.05em" }}>SKIN CLASSIFIER</div>
          </div>
        </div>
        <div style={{
          fontSize: 11, color: "#6366f1",
          background: "rgba(99,102,241,0.1)",
          border: "1px solid rgba(99,102,241,0.2)",
          padding: "4px 10px", borderRadius: 20, fontWeight: 600
        }}>
          88.7% Accuracy
        </div>
      </div>

      {/* Main layout */}
      <div style={{
        maxWidth: 1100,
        margin: "0 auto",
        padding: "2rem 1.5rem",
        display: "grid",
        gridTemplateColumns: result ? "1fr 1fr" : "1fr",
        gap: "1.5rem",
        alignItems: "start"
      }}>

        {/* LEFT COLUMN */}
        <div>

          {/* Hero text */}
          {!result && (
            <div style={{ marginBottom: "2rem" }}>
              <div style={{
                display: "inline-block",
                fontSize: 11, fontWeight: 700,
                letterSpacing: "0.12em",
                color: "#818cf8",
                background: "rgba(99,102,241,0.1)",
                border: "1px solid rgba(99,102,241,0.2)",
                padding: "4px 12px", borderRadius: 20, marginBottom: 16
              }}>
                AI-POWERED DERMATOLOGY
              </div>
              <h1 style={{
                fontSize: 36, fontWeight: 800, lineHeight: 1.2,
                background: "linear-gradient(135deg, #e2e8f0 0%, #a5b4fc 50%, #818cf8 100%)",
                WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent",
                marginBottom: 12
              }}>
                Skin Disease<br />Classification AI
              </h1>
              <p style={{ color: "#64748b", fontSize: 14, lineHeight: 1.7, maxWidth: 420 }}>
                Upload a dermoscopy image to instantly classify 7 types of skin conditions
                with AI explainability via Grad-CAM heatmaps.
              </p>

              {/* Stats row */}
              <div style={{ display: "flex", gap: 24, marginTop: 24 }}>
                {[
                  { value: "10K+", label: "Training Images" },
                  { value: "7",    label: "Disease Classes" },
                  { value: "88.7%", label: "Val Accuracy" }
                ].map((s, i) => (
                  <div key={i}>
                    <div style={{ fontSize: 20, fontWeight: 800, color: "#818cf8" }}>{s.value}</div>
                    <div style={{ fontSize: 11, color: "#4b5563", marginTop: 2 }}>{s.label}</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Upload card */}
          <div style={{
            background: "rgba(255,255,255,0.02)",
            border: `1px solid ${isDragging ? "rgba(99,102,241,0.6)" : "rgba(255,255,255,0.07)"}`,
            borderRadius: 16, overflow: "hidden"
          }}>
            {/* Card header */}
            <div style={{
              padding: "14px 20px",
              borderBottom: "1px solid rgba(255,255,255,0.05)",
              display: "flex", alignItems: "center", gap: 8
            }}>
              <div style={{
                width: 8, height: 8, borderRadius: "50%",
                background: file ? "#6bcb77" : "#4b5563"
              }}/>
              <span style={{ fontSize: 12, fontWeight: 600, color: "#64748b", letterSpacing: "0.05em" }}>
                {file ? "IMAGE READY" : "UPLOAD IMAGE"}
              </span>
            </div>

            {/* Dropzone */}
            <div
              onDrop={onDrop}
              onDragOver={e => { e.preventDefault(); setIsDragging(true) }}
              onDragLeave={() => setIsDragging(false)}
              onClick={() => inputRef.current.click()}
              style={{
                padding: preview ? 0 : "3rem 2rem",
                textAlign: "center", cursor: "pointer",
                background: isDragging ? "rgba(99,102,241,0.05)" : "transparent",
                transition: "all 0.2s"
              }}
            >
              {preview ? (
                <img src={preview} alt="preview" style={{
                  width: "100%", maxHeight: 280,
                  objectFit: "cover", display: "block"
                }} />
              ) : (
                <>
                  <div style={{
                    width: 64, height: 64, borderRadius: 16, margin: "0 auto 16px",
                    background: "rgba(99,102,241,0.1)",
                    border: "1px solid rgba(99,102,241,0.2)",
                    display: "flex", alignItems: "center", justifyContent: "center",
                    fontSize: 28
                  }}>📤</div>
                  <div style={{ color: "#94a3b8", fontSize: 14, marginBottom: 6 }}>
                    Drop your dermoscopy image here
                  </div>
                  <div style={{ color: "#374151", fontSize: 12 }}>
                    JPG, PNG • Click to browse
                  </div>
                </>
              )}
              <input ref={inputRef} type="file" accept="image/*"
                style={{ display: "none" }}
                onChange={e => onFile(e.target.files[0])} />
            </div>

            {/* File info + button */}
            <div style={{ padding: "14px 20px" }}>
              {file && (
                <div style={{
                  fontSize: 11, color: "#4b5563", marginBottom: 10,
                  display: "flex", justifyContent: "space-between"
                }}>
                  <span>📎 {file.name}</span>
                  <span>{(file.size / 1024).toFixed(1)} KB</span>
                </div>
              )}
              <button
                onClick={submit}
                disabled={!file || loading}
                style={{
                  width: "100%", padding: "12px",
                  fontSize: 14, fontWeight: 700,
                  borderRadius: 10, border: "none",
                  background: file && !loading
                    ? "linear-gradient(135deg, #6366f1, #8b5cf6)"
                    : "rgba(255,255,255,0.04)",
                  color: file && !loading ? "white" : "#374151",
                  cursor: file && !loading ? "pointer" : "not-allowed",
                  letterSpacing: "0.03em",
                  boxShadow: file && !loading
                    ? "0 4px 24px rgba(99,102,241,0.35)" : "none",
                  transition: "all 0.2s"
                }}
              >
                {loading ? "🔄  Analysing..." : "🚀  Classify Image"}
              </button>
            </div>
          </div>

          {/* Disease legend */}
          {!result && (
            <div style={{
              marginTop: "1.5rem",
              background: "rgba(255,255,255,0.02)",
              border: "1px solid rgba(255,255,255,0.07)",
              borderRadius: 16, padding: "1.2rem"
            }}>
              <div style={{ fontSize: 11, fontWeight: 700, color: "#4b5563",
                letterSpacing: "0.08em", marginBottom: 12 }}>
                DETECTABLE CONDITIONS
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                {Object.entries(CLASS_INFO).map(([name, info]) => (
                  <div key={name} style={{
                    display: "flex", alignItems: "center", gap: 6,
                    background: "rgba(255,255,255,0.03)",
                    border: "1px solid rgba(255,255,255,0.06)",
                    borderRadius: 8, padding: "5px 10px"
                  }}>
                    <div style={{
                      width: 6, height: 6, borderRadius: "50%",
                      background: info.color
                    }}/>
                    <span style={{ fontSize: 11, color: "#94a3b8" }}>{name}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* RIGHT COLUMN — Results */}
        {result && risk && (
          <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>

            {/* Risk banner */}
            <div style={{
              background: risk.bg,
              border: `1px solid ${risk.border}`,
              borderRadius: 14, padding: "16px 20px",
              display: "flex", alignItems: "center", gap: 14
            }}>
              <div style={{
                width: 44, height: 44, borderRadius: 12, flexShrink: 0,
                background: `${risk.color}20`,
                border: `1px solid ${risk.color}40`,
                display: "flex", alignItems: "center",
                justifyContent: "center", fontSize: 20
              }}>
                {risk.icon}
              </div>
              <div>
                <div style={{ fontSize: 12, fontWeight: 800,
                  color: risk.color, letterSpacing: "0.08em" }}>
                  {result.risk_level.toUpperCase()} RISK
                </div>
                <div style={{ fontSize: 13, color: "#94a3b8", marginTop: 3 }}>
                  {risk.label}
                </div>
              </div>
            </div>

            {/* Predictions */}
            <div style={{
              background: "rgba(255,255,255,0.02)",
              border: "1px solid rgba(255,255,255,0.07)",
              borderRadius: 14, overflow: "hidden"
            }}>
              <div style={{
                padding: "12px 18px",
                borderBottom: "1px solid rgba(255,255,255,0.05)",
                fontSize: 11, fontWeight: 700, color: "#4b5563",
                letterSpacing: "0.08em"
              }}>
                PREDICTIONS
              </div>
              <div style={{ padding: "12px" }}>
                {result.predictions.map((p, i) => {
                  const info = CLASS_INFO[p.disease]
                  return (
                    <div key={i} style={{
                      padding: "12px 14px", borderRadius: 10, marginBottom: 6,
                      background: i === 0
                        ? "rgba(99,102,241,0.12)"
                        : "rgba(255,255,255,0.02)",
                      border: `1px solid ${i === 0
                        ? "rgba(99,102,241,0.3)"
                        : "rgba(255,255,255,0.05)"}`
                    }}>
                      <div style={{
                        display: "flex", justifyContent: "space-between",
                        alignItems: "center", marginBottom: 8
                      }}>
                        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                          <div style={{
                            width: 28, height: 20, borderRadius: 4,
                            background: `${info?.color || "#6366f1"}20`,
                            border: `1px solid ${info?.color || "#6366f1"}40`,
                            display: "flex", alignItems: "center", justifyContent: "center",
                            fontSize: 9, fontWeight: 800,
                            color: info?.color || "#818cf8",
                            letterSpacing: "0.02em"
                          }}>
                            {info?.short || "?"}
                          </div>
                          <span style={{
                            fontSize: 13, fontWeight: i === 0 ? 600 : 400,
                            color: i === 0 ? "#c7d2fe" : "#64748b"
                          }}>
                            {p.disease}
                          </span>
                          {i === 0 && (
                            <span style={{
                              fontSize: 9, fontWeight: 700,
                              background: "rgba(99,102,241,0.25)",
                              color: "#a5b4fc", padding: "2px 6px",
                              borderRadius: 4, letterSpacing: "0.05em"
                            }}>TOP</span>
                          )}
                        </div>
                        <span style={{
                          fontSize: 15, fontWeight: 800,
                          color: i === 0 ? "#818cf8" : "#374151"
                        }}>
                          {p.confidence}%
                        </span>
                      </div>
                      {/* Progress bar */}
                      <div style={{
                        height: 3, borderRadius: 2,
                        background: "rgba(255,255,255,0.05)"
                      }}>
                        <div style={{
                          height: "100%", borderRadius: 2,
                          width: `${p.confidence}%`,
                          background: i === 0
                            ? "linear-gradient(90deg, #6366f1, #a5b4fc)"
                            : "rgba(255,255,255,0.08)",
                          transition: "width 1s ease"
                        }}/>
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>

            {/* Grad-CAM */}
            {result.gradcam && (
              <div style={{
                background: "rgba(255,255,255,0.02)",
                border: "1px solid rgba(255,255,255,0.07)",
                borderRadius: 14, overflow: "hidden"
              }}>
                <div style={{
                  padding: "12px 18px",
                  borderBottom: "1px solid rgba(255,255,255,0.05)",
                  display: "flex", justifyContent: "space-between", alignItems: "center"
                }}>
                  <span style={{ fontSize: 11, fontWeight: 700,
                    color: "#4b5563", letterSpacing: "0.08em" }}>
                    🔥 GRAD-CAM HEATMAP
                  </span>
                  <button
                    onClick={() => setShowHeatmap(!showHeatmap)}
                    style={{
                      fontSize: 11, color: "#6366f1", background: "none",
                      border: "1px solid rgba(99,102,241,0.3)",
                      borderRadius: 6, padding: "3px 8px", cursor: "pointer"
                    }}
                  >
                    {showHeatmap ? "Hide" : "Show"}
                  </button>
                </div>
                {showHeatmap && (
                  <div style={{ padding: 12 }}>
                    <img
                      src={`data:image/png;base64,${result.gradcam}`}
                      alt="Grad-CAM"
                      style={{
                        width: "100%", maxHeight: 200,
                        objectFit: "cover", borderRadius: 8,
                        border: "1px solid rgba(255,255,255,0.06)"
                      }}
                    />
                    <p style={{ fontSize: 11, color: "#374151", marginTop: 8, lineHeight: 1.5 }}>
                      🔴 Red/yellow = high influence regions &nbsp;•&nbsp; 🔵 Blue = low influence
                    </p>
                  </div>
                )}
              </div>
            )}

            {/* History */}
            {history.length > 0 && (
              <div style={{
                background: "rgba(255,255,255,0.02)",
                border: "1px solid rgba(255,255,255,0.07)",
                borderRadius: 14, overflow: "hidden"
              }}>
                <div style={{
                  padding: "12px 18px",
                  borderBottom: "1px solid rgba(255,255,255,0.05)",
                  fontSize: 11, fontWeight: 700, color: "#4b5563",
                  letterSpacing: "0.08em"
                }}>
                  RECENT PREDICTIONS
                </div>
                <div style={{ padding: "8px 12px" }}>
                  {history.slice(0, 5).map((h, i) => {
                    const rc = RISK_CONFIG[h.risk]
                    return (
                      <div key={i} style={{
                        display: "flex", justifyContent: "space-between",
                        alignItems: "center", padding: "8px 6px",
                        borderBottom: i < 4 ? "1px solid rgba(255,255,255,0.04)" : "none"
                      }}>
                        <div>
                          <div style={{ fontSize: 12, fontWeight: 500, color: "#94a3b8" }}>
                            {h.disease}
                          </div>
                          <div style={{ fontSize: 10, color: "#374151", marginTop: 1 }}>
                            {h.time}
                          </div>
                        </div>
                        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                          <span style={{ fontSize: 12, color: "#4b5563" }}>
                            {h.confidence}%
                          </span>
                          <span style={{
                            fontSize: 9, fontWeight: 700,
                            padding: "2px 8px", borderRadius: 20,
                            background: rc?.bg, color: rc?.color,
                            border: `1px solid ${rc?.border}`,
                            letterSpacing: "0.06em"
                          }}>
                            {h.risk.toUpperCase()}
                          </span>
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>
            )}

            {/* New image button */}
            <button
              onClick={() => { setFile(null); setPreview(null); setResult(null) }}
              style={{
                width: "100%", padding: "10px",
                fontSize: 13, fontWeight: 600,
                borderRadius: 10, cursor: "pointer",
                background: "rgba(255,255,255,0.03)",
                border: "1px solid rgba(255,255,255,0.08)",
                color: "#64748b"
              }}
            >
              ↩ Classify Another Image
            </button>
          </div>
        )}
      </div>

      {/* Footer */}
      <div style={{
        textAlign: "center", padding: "1.5rem",
        borderTop: "1px solid rgba(255,255,255,0.04)",
        fontSize: 11, color: "#1f2937"
      }}>
        For educational purposes only • Not a substitute for professional medical diagnosis
      </div>
    </div>
  )
}