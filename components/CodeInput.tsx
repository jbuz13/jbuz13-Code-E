
import React, { useState, useCallback } from 'react';
import { SUPPORTED_LANGUAGES } from '../constants';
import { Spinner } from './Spinner';
import { SparklesIcon } from './icons/SparklesIcon';

interface CodeInputProps {
  code: string;
  setCode: (code: string) => void;
  language: string;
  setLanguage: (language: string) => void;
  context: string;
  setContext: (context: string) => void;
  onReview: () => void;
  isLoading: boolean;
}

export const CodeInput: React.FC<CodeInputProps> = ({ code, setCode, language, setLanguage, context, setContext, onReview, isLoading }) => {
  const [isDragging, setIsDragging] = useState(false);
  const [isContextOpen, setIsContextOpen] = useState(false);

  const handleDragEnter = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    if (isLoading) return;
    setIsDragging(true);
  }, [isLoading]);

  const handleDragLeave = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  }, []);

  const handleDragOver = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
  }, []);

  const handleDrop = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    if (isLoading) return;

    const files = e.dataTransfer.files;
    if (files && files.length > 0) {
      const file = files[0];
      const reader = new FileReader();

      reader.onload = (loadEvent) => {
        const fileContent = loadEvent.target?.result as string;
        if (fileContent) {
          setCode(fileContent);

          const fileExtension = file.name.split('.').pop()?.toLowerCase();
          if (fileExtension) {
            const matchedLanguage = SUPPORTED_LANGUAGES.find(lang => 
              lang.extensions?.includes(fileExtension)
            );
            if (matchedLanguage) {
              setLanguage(matchedLanguage.value);
            }
          }
        }
      };
      reader.onerror = () => {
        console.error("Failed to read the file.");
      }
      reader.readAsText(file);
    }
  }, [isLoading, setCode, setLanguage]);


  return (
    <div 
      className="relative flex flex-col h-[calc(100vh-10rem)] bg-black/50 backdrop-blur-sm rounded-lg neon-glow transition-all duration-300"
      onDragEnter={handleDragEnter}
      onDragLeave={handleDragLeave}
      onDragOver={handleDragOver}
      onDrop={handleDrop}
    >
       {isDragging && (
        <div className="absolute inset-0 bg-black/70 backdrop-blur-sm border-2 border-dashed border-[#00d9ff] rounded-lg flex flex-col items-center justify-center z-10 pointer-events-none">
          <svg xmlns="http://www.w3.org/2000/svg" className="h-16 w-16 text-[#00d9ff] mb-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
          </svg>
          <p className="text-xl font-bold text-white">Drop your file here</p>
          <p className="text-[#00d9ff]">The language will be auto-detected.</p>
        </div>
      )}

      <div className="flex-shrink-0 p-4 border-b border-[#0077ff] flex items-center justify-between">
        <h2 className="text-lg font-bold text-gray-200">CODE INPUT</h2>
        <div className="relative">
          <select
            value={language}
            onChange={(e) => setLanguage(e.target.value)}
            className="tron-select text-sm rounded-md block w-full pl-3 pr-10 py-1.5"
            disabled={isLoading}
          >
            {SUPPORTED_LANGUAGES.map((lang) => (
              <option key={lang.value} value={lang.value}>
                {lang.label}
              </option>
            ))}
          </select>
        </div>
      </div>
      <div className="flex-grow p-1">
        <textarea
          value={code}
          onChange={(e) => setCode(e.target.value)}
          placeholder="// Paste your code here or drop a file..."
          className="w-full h-full p-3 bg-transparent text-gray-300 font-mono resize-none focus:outline-none placeholder-gray-500"
          spellCheck="false"
          disabled={isLoading}
        />
      </div>
      <div className="flex-shrink-0 p-4 border-t border-[#0077ff]">
         <div className="mb-4">
            <button 
                onClick={() => setIsContextOpen(!isContextOpen)}
                className="w-full flex justify-between items-center text-left text-gray-300 hover:text-white focus:outline-none py-1"
                aria-expanded={isContextOpen}
                aria-controls="context-panel"
            >
                <span className="font-semibold">Add Context or Instructions (Optional)</span>
                <svg 
                    className={`w-5 h-5 transition-transform duration-300 ${isContextOpen ? 'rotate-180' : ''}`} 
                    xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
                </svg>
            </button>
            {isContextOpen && (
                <div className="mt-2" id="context-panel">
                    <textarea
                        value={context}
                        onChange={(e) => setContext(e.target.value)}
                        placeholder="e.g., 'Focus on security vulnerabilities.'"
                        className="tron-textarea w-full h-24 p-2 rounded-md text-sm"
                        spellCheck="false"
                        disabled={isLoading}
                    />
                </div>
            )}
        </div>
        <button
          onClick={onReview}
          disabled={isLoading || !code.trim()}
          className="tron-button w-full flex items-center justify-center font-bold py-3 px-4 rounded-lg"
        >
          {isLoading ? (
            <>
              <Spinner className="h-5 w-5 mr-2" />
              ANALYZING...
            </>
          ) : (
             <>
              <SparklesIcon className="h-5 w-5 mr-2" />
              REVIEW CODE
            </>
          )}
        </button>
      </div>
    </div>
  );
};
