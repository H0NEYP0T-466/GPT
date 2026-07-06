import { useState } from 'react'
import './App.css'

function App() {
  const [response, setResponse] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [tokensInput, setTokensInput] = useState<string>("500")

  const handleGenerate = async () => {
    setLoading(true)
    setError(null)
    setResponse(null)
    const tokens = Math.max(1, parseInt(tokensInput) || 500)
    try {
      const res = await fetch(`http://localhost:8010/generate?tokens=${tokens}`)
      if (!res.ok) throw new Error(`Server error: ${res.status}`)
      const text = await res.text()
      // Convert literal \n to actual newlines
      const formatted = text.replace(/\\n/g, '\n')
      setResponse(formatted)
    } catch (err: any) {
      setError(err.message || 'Failed to generate')
    } finally {
      setLoading(false)
    }
  }

  const renderResponse = (text: string) => {
    return text.split('\n').map((line, i) => (
      <span key={i}>
        {line}
        {i < text.split('\n').length - 1 && <br />}
      </span>
    ))
  }

  return (
    <div className="app">
      <header className="header">
        <div className="header-inner">
          <div className="logo">
            <span className="logo-mark">✦</span>
            <span className="logo-text">GPT</span>
          </div>
          <span className="badge">Text Generator</span>
        </div>
      </header>

      <main className="main">
        <section className="hero">
          <h1 className="hero-title">Generate Text</h1>
          <p className="hero-subtitle">
            Click the button below to generate text from your custom GPT model.
          </p>
        </section>

        <section className="controls-section">
          <div className="tokens-input-group">
            <label className="tokens-label" htmlFor="tokens-input">
              Max Tokens
            </label>
            <input
              id="tokens-input"
              type="number"
              className="tokens-input"
              value={tokensInput}
              onChange={(e) => setTokensInput(e.target.value)}
              min="1"
              max="4096"
              placeholder="500"
            />
          </div>

          <button
            className={`generate-btn ${loading ? 'loading' : ''}`}
            onClick={handleGenerate}
            disabled={loading}
          >
            {loading ? (
              <span className="btn-content">
                <span className="spinner"></span>
                Generating...
              </span>
            ) : (
              <span className="btn-content">
                <span className="btn-icon">✦</span>
                Generate Text
              </span>
            )}
          </button>
        </section>

        {error && (
          <div className="error-box">
            <span className="error-icon">⚠</span>
            <span>{error}</span>
          </div>
        )}

        {response && (
          <div className="response-card">
            <div className="response-header">
              <span className="response-dot"></span>
              <span className="response-label">Generated Text</span>
              <span className="response-meta">{tokensInput || 500} tokens max</span>
            </div>
            <div className="response-body">
              {renderResponse(response)}
            </div>
          </div>
        )}
      </main>

      <footer className="footer">
        <span>Powered by your custom GPT model</span>
      </footer>
    </div>
  )
}

export default App
