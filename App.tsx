import React, { useState, useCallback } from 'react';
import { Header } from './components/Header';
import { CodeInput } from './components/CodeInput';
import { FeedbackDisplay } from './components/FeedbackDisplay';
import { reviewCode, continueChat } from './services/geminiService';
import { SUPPORTED_LANGUAGES } from './constants';
import type { ChatMessage } from './types';

const App: React.FC = () => {
  const [code, setCode] = useState<string>('');
  const [language, setLanguage] = useState<string>(SUPPORTED_LANGUAGES[0].value);
  const [context, setContext] = useState<string>('');
  const [feedback, setFeedback] = useState<string>('');
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const [isReviewComplete, setIsReviewComplete] = useState<boolean>(false);
  const [chatHistory, setChatHistory] = useState<ChatMessage[]>([]);
  const [isChatLoading, setIsChatLoading] = useState<boolean>(false);
  const [currentChatResponse, setCurrentChatResponse] = useState<string>('');

  const handleReview = useCallback(async () => {
    if (!code.trim()) {
      setError('Please enter some code to review.');
      return;
    }
    // Reset state for a new review
    setIsLoading(true);
    setError(null);
    setFeedback('');
    setIsReviewComplete(false);
    setChatHistory([]);
    setCurrentChatResponse('');

    try {
      await reviewCode(code, language, context, (chunk) => {
        setFeedback((prev) => prev + chunk);
      });
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'An unknown error occurred.';
      setError(errorMessage);
      console.error(err);
    } finally {
      setIsLoading(false);
      setIsReviewComplete(true);
    }
  }, [code, language, context]);

  const handleSendMessage = useCallback(async (message: string) => {
    if (!message.trim() || isChatLoading) return;

    setIsChatLoading(true);
    const newMessage: ChatMessage = { role: 'user', parts: [{ text: message }] };
    setChatHistory((prev) => [...prev, newMessage]);
    setCurrentChatResponse('');

    let fullResponse = '';
    try {
      await continueChat(code, feedback, chatHistory, message, (chunk) => {
        fullResponse += chunk;
        setCurrentChatResponse(fullResponse);
      });
    } catch (err) {
       const errorMessage = err instanceof Error ? err.message : 'An unknown error occurred.';
       setError(errorMessage); // Display error in the main error handler
       console.error(err);
    } finally {
      if (fullResponse) {
        const modelMessage: ChatMessage = { role: 'model', parts: [{ text: fullResponse }]};
        setChatHistory((prev) => [...prev, modelMessage]);
      }
      setCurrentChatResponse('');
      setIsChatLoading(false);
    }
  }, [code, feedback, chatHistory, isChatLoading]);

  return (
    <div className="min-h-screen bg-transparent text-gray-200 font-['Orbitron',_sans-serif]">
      <Header />
      <main className="p-4 sm:p-6 lg:p-8">
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8 max-w-7xl mx-auto">
          <CodeInput
            code={code}
            setCode={setCode}
            language={language}
            setLanguage={setLanguage}
            context={context}
            setContext={setContext}
            onReview={handleReview}
            isLoading={isLoading}
          />
          <FeedbackDisplay
            feedback={feedback}
            isLoading={isLoading}
            error={error}
            isReviewComplete={isReviewComplete}
            chatHistory={chatHistory}
            isChatLoading={isChatLoading}
            currentChatResponse={currentChatResponse}
            onSendMessage={handleSendMessage}
          />
        </div>
      </main>
    </div>
  );
};

export default App;
