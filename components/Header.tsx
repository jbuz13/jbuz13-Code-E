import React from 'react';
import { CodeIcon } from './icons/CodeIcon';
import { SparklesIcon } from './icons/SparklesIcon';

export const Header: React.FC = () => {
  return (
    <header className="bg-black/30 backdrop-blur-sm border-b border-[#00d9ff] sticky top-0 z-10 shadow-[0_4px_14px_0_rgba(0,217,255,0.3)]">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:p-8">
        <div className="flex items-center justify-center sm:justify-start h-16">
          <div className="flex items-center space-x-3">
            <CodeIcon className="h-8 w-8 text-[#00d9ff]" />
            <div className="flex flex-col">
              <h1 className="text-2xl font-bold text-gray-100 leading-tight tracking-wider">
                Code-E
              </h1>
              <p className="text-xs text-gray-400 -mt-1 tracking-widest">Your AI/ML Code Companion</p>
            </div>
            <SparklesIcon className="h-6 w-6 text-yellow-400" />
          </div>
        </div>
      </div>
    </header>
  );
};
