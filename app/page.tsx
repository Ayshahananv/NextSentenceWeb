'use client';

import { useState, useEffect, useRef } from 'react';

interface Metric {
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  latency: number;
  completion_time: number;
  model: string;
  timestamp: string;
  suggestion: string;
}

const MODEL = { id: 'groq-llama-3.1-8b-instant', name: 'Groq - Llama 3.1 8B Instant' };

export default function Home() {
  const [text, setText] = useState('');
  const [suggestion, setSuggestion] = useState('');
  const [metrics, setMetrics] = useState<Metric[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const prevTextRef = useRef('');
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const currentText = text;
    const prevText = prevTextRef.current;
    
    // Clear suggestion when text changes (user is typing)
    if (currentText !== prevText) {
      setSuggestion('');
    }
    
    if (currentText.endsWith(' ') && currentText.length > prevText.length && currentText.trim().length > 0) {
      fetchCompletion(currentText);
    }
    
    prevTextRef.current = currentText;
  }, [text]);

  const fetchCompletion = async (inputText: string) => {
    setIsLoading(true);
    try {
      const response = await fetch('/api/complete', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          text: inputText.trim()
        }),
      });

      if (!response.ok) {
        const error = await response.json();
        console.error('API Error:', error);
        throw new Error(error.error || 'Failed to fetch');
      }

      const data = await response.json();
      
      // Set the suggestion for display
      setSuggestion(data.suggestion || '');
      
      const newMetric: Metric = {
        ...data.metrics,
        suggestion: data.suggestion,
      };
      
      setMetrics(prev => [...prev, newMetric]);
    } catch (error) {
      console.error('Error fetching completion:', error);
    } finally {
      setIsLoading(false);
    }
  };

  const clearMetrics = () => {
    setMetrics([]);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Tab' && suggestion) {
      e.preventDefault();
      setText(text + suggestion);
      setSuggestion('');
    }
  };

  const formatTime = (ms: number) => {
    if (ms < 1000) return `${ms}ms`;
    return `${(ms / 1000).toFixed(2)}s`;
  };

  const calculateStats = () => {
    if (metrics.length === 0) return null;
    
    const totalInput = metrics.reduce((sum, m) => sum + m.input_tokens, 0);
    const totalOutput = metrics.reduce((sum, m) => sum + m.output_tokens, 0);
    const avgLatency = metrics.reduce((sum, m) => sum + m.latency, 0) / metrics.length;
    
    return {
      totalCalls: metrics.length,
      totalInput,
      totalOutput,
      avgLatency
    };
  };

  return (
    <div className="min-h-screen bg-gray-50 p-8">
      <div className="max-w-6xl mx-auto">
        <div className="mb-6">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h1 className="text-3xl font-bold text-gray-900">Next Word Predictor</h1>
              <p className="text-gray-600 mt-2">Type and press space to get next 3 word predictions</p>
            </div>
            <div className="flex flex-col items-end">
              <span className="text-sm font-medium text-gray-700 px-4 py-2 bg-gray-100 rounded-lg">
                {MODEL.name}
              </span>
            </div>
          </div>
        </div>
        
        <div className="bg-white rounded-lg shadow-lg p-6 mb-8">
          <div className="relative">
            <div className="relative">
              {/* Ghost text for suggestion */}
              <div className="absolute inset-0 p-4 pointer-events-none overflow-hidden">
                <div className="whitespace-pre-wrap break-words font-mono text-base" style={{ lineHeight: '1.5' }}>
                  <span className="opacity-0">{text}</span>
                  <span className="text-gray-400">{suggestion}</span>
                </div>
              </div>
              
              {/* Actual textarea */}
              <textarea
                ref={textareaRef}
                value={text}
                onChange={(e) => setText(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Start typing and press space to get next 3 word predictions..."
                className="w-full p-4 border-2 border-gray-200 rounded-lg resize-none focus:outline-none focus:border-blue-500 transition-colors font-mono text-base relative bg-transparent"
                rows={8}
                style={{ lineHeight: '1.5' }}
              />
            </div>
            {isLoading && (
              <div className="absolute top-2 right-2">
                <div className="animate-spin rounded-full h-6 w-6 border-b-2 border-blue-500"></div>
              </div>
            )}
          </div>
          
          <div className="mt-4 flex justify-between items-center">
            <div className="text-sm text-gray-500">
              Words: {text.trim().split(/\s+/).filter(Boolean).length}
              {suggestion && (
                <span className="ml-4 text-blue-600">
                  Press Tab to accept suggestion
                </span>
              )}
            </div>
            <button
              onClick={clearMetrics}
              className="px-4 py-2 bg-red-500 text-white rounded-lg hover:bg-red-600 transition-colors"
            >
              Clear Metrics
            </button>
          </div>
        </div>

        {calculateStats() && (
          <div className="bg-blue-50 rounded-lg p-4 mb-4 border border-blue-200">
            <h3 className="font-semibold text-blue-900 mb-2">Session Statistics</h3>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
              <div>
                <span className="text-blue-700">Total Calls:</span>
                <div className="font-mono font-semibold text-lg">{calculateStats()!.totalCalls}</div>
              </div>
              <div>
                <span className="text-blue-700">Total Input:</span>
                <div className="font-mono font-semibold text-lg">{calculateStats()!.totalInput}</div>
              </div>
              <div>
                <span className="text-blue-700">Total Output:</span>
                <div className="font-mono font-semibold text-lg">{calculateStats()!.totalOutput}</div>
              </div>
              <div>
                <span className="text-blue-700">Avg Latency:</span>
                <div className="font-mono font-semibold text-lg">{formatTime(calculateStats()!.avgLatency)}</div>
              </div>
            </div>
          </div>
        )}

        <div className="bg-white rounded-lg shadow-lg p-6">
          <h2 className="text-xl font-semibold mb-4 flex items-center justify-between">
            API Call Metrics
            <span className="text-sm font-normal text-gray-500">
              Model: {MODEL.name}
            </span>
          </h2>
          
          <div className="space-y-3 max-h-96 overflow-y-auto">
            {metrics.length === 0 ? (
              <p className="text-gray-500 text-center py-8">No API calls yet. Start typing and press space!</p>
            ) : (
              metrics.map((metric, index) => (
                <div key={index} className="border border-gray-200 rounded-lg p-4 hover:bg-gray-50 transition-colors">
                  <div className="flex items-start justify-between mb-2">
                    <span className="font-medium text-gray-900">Call #{index + 1}</span>
                    <span className="text-xs text-gray-500">
                      {new Date(metric.timestamp).toLocaleTimeString()}
                    </span>
                  </div>
                  
                  <div className="mb-3 p-2 bg-blue-50 rounded text-sm text-gray-700 italic">
                    "{metric.suggestion}"
                  </div>
                  
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-sm">
                    <div className="flex justify-between">
                      <span className="text-gray-600">Input:</span>
                      <span className="font-mono">{metric.input_tokens}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-gray-600">Output:</span>
                      <span className="font-mono">{metric.output_tokens}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-gray-600">Total:</span>
                      <span className="font-mono">{metric.total_tokens}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-gray-600">Latency:</span>
                      <span className="font-mono">{formatTime(metric.latency)}</span>
                    </div>
                  </div>
                  
                  <div className="mt-2 pt-2 border-t border-gray-100">
                    <div className="flex justify-between text-xs text-gray-500">
                      <span>Model: {metric.model}</span>
                      <span>Completion: {metric.completion_time.toFixed(3)}s</span>
                    </div>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}