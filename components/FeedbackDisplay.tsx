import React, { useEffect, useRef, useState, useCallback } from 'react';
import { Spinner } from './Spinner';
import { ClipboardIcon } from './icons/ClipboardIcon';
import { CheckIcon } from './icons/CheckIcon';
import { SendIcon } from './icons/SendIcon';
import type { ChatMessage } from '../types';


// @ts-ignore
const { marked } = window;
// @ts-ignore
const { hljs } = window;

interface FeedbackDisplayProps {
  feedback: string;
  isLoading: boolean;
  error: string | null;
  isReviewComplete: boolean;
  chatHistory: ChatMessage[];
  isChatLoading: boolean;
  currentChatResponse: string;
  onSendMessage: (message: string) => void;
}

const ChatInput: React.FC<{ onSendMessage: (message: string) => void; isLoading: boolean; }> = ({ onSendMessage, isLoading }) => {
    const [message, setMessage] = useState('');
    const textareaRef = useRef<HTMLTextAreaElement>(null);

    const handleSubmit = (e: React.FormEvent) => {
        e.preventDefault();
        if (message.trim() && !isLoading) {
            onSendMessage(message);
            setMessage('');
        }
    };
    
    const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            handleSubmit(e as any);
        }
    };

    useEffect(() => {
        if (textareaRef.current) {
            textareaRef.current.style.height = 'auto';
            textareaRef.current.style.height = `${textareaRef.current.scrollHeight}px`;
        }
    }, [message]);

    return (
        <form onSubmit={handleSubmit} className="relative">
            <textarea
                ref={textareaRef}
                value={message}
                onChange={(e) => setMessage(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Ask a follow-up question..."
                className="tron-textarea w-full p-3 pr-12 rounded-lg resize-none placeholder-gray-400"
                rows={1}
                disabled={isLoading}
                style={{ maxHeight: '150px', overflowY: 'auto' }}
            />
            <button
                type="submit"
                disabled={isLoading || !message.trim()}
                className="absolute right-2 top-1/2 -translate-y-1/2 p-2 rounded-full bg-[#0077ff]/50 hover:bg-[#0077ff]/80 disabled:bg-gray-700/50 disabled:cursor-not-allowed transition-colors"
                aria-label="Send message"
            >
                {isLoading ? <Spinner className="h-5 w-5 text-cyan-400" /> : <SendIcon className="h-5 w-5 text-cyan-400" />}
            </button>
        </form>
    );
};

const MemoizedChatMessage: React.FC<{ message: ChatMessage }> = React.memo(({ message }) => {
    const contentRef = useRef<HTMLDivElement>(null);
    const htmlContent = marked.parse(message.parts[0].text);
    
    useEffect(() => {
        if (contentRef.current) {
            contentRef.current.querySelectorAll('pre code').forEach((block) => {
                hljs.highlightElement(block as HTMLElement);
            });
        }
    }, [htmlContent]);

    const isUser = message.role === 'user';
    const bubbleClasses = isUser
      ? 'bg-cyan-900/20 neon-glow'
      : 'bg-indigo-900/20 neon-glow-secondary';

    return (
        <div className={`flex my-4 ${isUser ? 'justify-end' : 'justify-start'}`}>
            <div
              className={`p-4 rounded-lg max-w-2xl prose prose-invert prose-pre:bg-black/50 prose-pre:rounded-md prose-pre:border prose-pre:border-[#0077ff] ${bubbleClasses}`}
              ref={contentRef}
              dangerouslySetInnerHTML={{ __html: htmlContent }}
            />
        </div>
    );
});

export const FeedbackDisplay: React.FC<FeedbackDisplayProps> = (props) => {
  const { feedback, isLoading, error, isReviewComplete, chatHistory, isChatLoading, currentChatResponse, onSendMessage } = props;
  const contentRef = useRef<HTMLDivElement>(null);
  const chatContainerRef = useRef<HTMLDivElement>(null);
  const [isCopied, setIsCopied] = useState(false);

  const parsedFeedback = marked.parse(feedback);

  useEffect(() => {
    if (contentRef.current) {
        contentRef.current.innerHTML = parsedFeedback;
        contentRef.current.querySelectorAll('pre code').forEach((block) => {
            hljs.highlightElement(block as HTMLElement);
        });
    }
  }, [parsedFeedback]);

  useEffect(() => {
    if (chatContainerRef.current) {
      chatContainerRef.current.scrollTop = chatContainerRef.current.scrollHeight;
    }
  }, [chatHistory, currentChatResponse]);
  
  const handleCopy = useCallback(() => {
    if (feedback && navigator.clipboard) {
      navigator.clipboard.writeText(feedback).then(() => {
        setIsCopied(true);
        setTimeout(() => setIsCopied(false), 2000);
      }).catch(err => {
        console.error("Failed to copy text: ", err);
      });
    }
  }, [feedback]);


  const renderInitialState = () => (
    <div className="flex flex-col items-center justify-center h-full text-center text-gray-500 p-6">
      <svg xmlns="http://www.w3.org/2000/svg" className="h-16 w-16 mb-4 text-[#0077ff]" fill="none" viewBox="0 0 24 24" stroke="currentColor">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1} d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z" />
      </svg>
      <h3 className="text-xl font-semibold text-gray-400">AI FEEDBACK PANEL</h3>
      <p className="mt-2 max-w-md">Your code review will appear here. After the initial review, you can ask follow-up questions.</p>
    </div>
  );

  const renderLoadingState = () => (
    <div className="flex flex-col items-center justify-center h-full text-gray-400 p-6">
      <Spinner className="h-10 w-10 mb-4" />
      <p className="text-lg tracking-widest">CODE-E IS THINKING...</p>
      <p className="text-sm text-cyan-400">YOUR EXPERT REVIEW IS BEING GENERATED</p>
    </div>
  );
  
  const renderErrorState = () => (
    <div className="flex items-center justify-center h-full p-6">
      <div className="bg-red-900/50 border border-red-500 text-red-300 px-4 py-3 rounded-lg" role="alert">
        <strong className="font-bold">SYSTEM ERROR: </strong>
        <span className="block sm:inline">{error}</span>
      </div>
    </div>
  );

  if (isLoading && !feedback) return renderLoadingState();
  if (error) return renderErrorState();
  if (!feedback && !isLoading) return renderInitialState();

  return (
    <div className="flex flex-col h-[calc(100vh-10rem)] bg-black/50 backdrop-blur-sm rounded-lg neon-glow">
      <div className="relative flex-grow overflow-y-auto" ref={chatContainerRef}>
        <div className="p-6">
          <div
            ref={contentRef}
            className="prose prose-invert max-w-none prose-pre:bg-black/50 prose-pre:rounded-md prose-pre:border prose-pre:border-[#0077ff]"
          />
          {isReviewComplete && (
            <div className="mt-6 border-t border-[#0077ff] pt-4">
              {chatHistory.map((msg, index) => <MemoizedChatMessage key={index} message={msg} />)}
              {currentChatResponse && <MemoizedChatMessage message={{role: 'model', parts: [{ text: currentChatResponse }]}} />}
            </div>
          )}
        </div>
        {feedback && !isLoading && (
          <button
            onClick={handleCopy}
            className="absolute top-4 right-4 bg-black/50 backdrop-blur-sm border border-[#0077ff] text-gray-300 hover:text-white hover:border-cyan-400 hover:shadow-[0_0_10px_rgba(0,217,255,0.4)] font-medium py-1.5 px-3 rounded-lg flex items-center transition-all duration-200 z-10"
            aria-label="Copy initial feedback"
          >
            {isCopied ? (
              <><CheckIcon className="h-5 w-5 mr-2 text-green-400" /> Copied!</>
            ) : (
              <><ClipboardIcon className="h-5 w-5 mr-2" /> Copy</>
            )}
          </button>
        )}
      </div>

      {isReviewComplete && (
        <div className="flex-shrink-0 p-4 border-t border-[#0077ff] bg-black/30">
          <ChatInput onSendMessage={onSendMessage} isLoading={isChatLoading} />
        </div>
      )}
    </div>
  );
};
