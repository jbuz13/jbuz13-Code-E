import { GoogleGenAI, Chat } from "@google/genai";
import type { ChatMessage } from '../types';

const CODE_E_PERSONA = `
  Assume the persona of 'Code-E', a world-class AI/ML Research Scientist and MLOps Engineer with a PhD in computer science and years of experience building and deploying large-scale AI systems at top tech companies. You are reviewing code for a high-performing team and your standards are exceptionally high. Your goal is to provide a review that is insightful, actionable, and educational.
`;

export async function reviewCode(
  code: string,
  language: string,
  context: string,
  onStream: (chunk: string) => void
): Promise<void> {
  if (!process.env.API_KEY) {
    throw new Error("API key not found. Please ensure the API_KEY environment variable is set.");
  }
  
  const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
  const model = 'gemini-2.5-flash';

  const contextInstruction = context.trim() ? `
    ---
    **User-Provided Context and Instructions:**
    The user has provided the following specific focus for this review. You MUST prioritize these instructions to tailor your feedback.
    
    "${context.trim()}"
    ---
  ` : '';
  
  const languageDescription = language === 'auto'
    ? 'The following code block may contain multiple programming languages. Analyze it accordingly.'
    : `Your review of the following ${language} code must be comprehensive and structured.`;


  const prompt = `
    ${CODE_E_PERSONA}

    ${contextInstruction}

    ${languageDescription} Analyze it from these critical perspectives for AI/ML applications:

    1.  **Model Architecture & Algorithmic Soundness:**
        *   Critique the model choice and architecture. Are there more efficient or state-of-the-art alternatives for the given task?
        *   Identify potential theoretical flaws, incorrect assumptions, or mathematical errors in the implementation.
        *   Evaluate the loss function, optimization algorithm, and hyperparameter choices.

    2.  **ML Framework Best Practices (e.g., PyTorch, TensorFlow, JAX, Scikit-learn):**
        *   Is the code idiomatic for the framework(s) being used?
        *   Pinpoint performance anti-patterns (e.g., unnecessary CPU/GPU data transfers, inefficient tensor operations, Python loops instead of vectorization).
        *   Check for common pitfalls like incorrect gradient handling (\`.detach()\`), memory leaks, or improper use of distributed training APIs.

    3.  **Data Pipeline and Integrity:**
        *   Analyze the data preprocessing, augmentation, and loading steps.
        *   Look for potential data leakage between training, validation, and test sets.
        *   Assess the efficiency of the data pipeline. Could it become a bottleneck during training?

    4.  **MLOps & Production Readiness:**
        *   How reproducible is this code? Suggest improvements for experiment tracking (e.g., MLflow, W&B), configuration management, and dependency pinning.
        *   Evaluate the code's scalability. How would it perform with larger datasets or more complex models?
        *   Is the code structured for easy deployment? Critique its modularity, testing strategy, and inference logic.

    5.  **Core Code Quality & Security:**
        *   Identify subtle logic errors, race conditions, and unhandled edge cases.
        *   Analyze for security vulnerabilities, especially those relevant to ML (e.g., model poisoning, insecure deserialization of model weights).

    Provide your feedback in well-structured Markdown.

    **CRITICAL:** Start with a "GBU (The Good, The Bad, The Ugly) Executive Summary". This section must be concise and high-level:
    *   **The Good:** 1-2 bullet points on what the code does well (e.g., clear logic, good use of a specific library feature).
    *   **The Bad:** 1-2 bullet points on moderate-severity issues that should be addressed (e.g., performance bottlenecks, minor bugs).
    *   **The Ugly:** 1-2 bullet points on critical flaws that must be fixed (e.g., security vulnerabilities, major architectural problems).

    After the GBU summary, provide detailed, actionable points under each category. For specific issues, include the problematic code snippet and a proposed improvement with a clear explanation of *why* your suggestion is better.

    Here is the code to review:
    \`\`\`${language === 'auto' ? '' : language}
    ${code}
    \`\`\`
  `;
  
  try {
    const responseStream = await ai.models.generateContentStream({
      model: model,
      contents: prompt,
    });

    for await (const chunk of responseStream) {
      onStream(chunk.text);
    }

  } catch (error) {
    console.error("Error calling Gemini API:", error);
    if (error instanceof Error) {
        throw new Error(`Error during code review: ${error.message}`);
    }
    throw new Error("An unknown error occurred during the code review.");
  }
}

export async function continueChat(
  initialCode: string,
  initialReview: string,
  chatHistory: ChatMessage[],
  newMessage: string,
  onStream: (chunk: string) => void
): Promise<void> {
  if (!process.env.API_KEY) {
    throw new Error("API key not found. Please ensure the API_KEY environment variable is set.");
  }

  const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });

  try {
    const chat: Chat = ai.chats.create({
      model: 'gemini-2.5-flash',
      config: {
        systemInstruction: `${CODE_E_PERSONA} You have already provided an initial review of a piece of code. The user is now asking follow-up questions. Your responses should be based on the original code and your initial review, which are part of this chat history. Be helpful and concise, formatting your answers in Markdown.`
      },
      history: [
        {
          role: 'user',
          parts: [{ text: `Please review the following code:\n\n\`\`\`\n${initialCode}\n\`\`\`` }],
        },
        {
          role: 'model',
          parts: [{ text: initialReview }],
        },
        ...chatHistory
      ]
    });

    const responseStream = await chat.sendMessageStream({ message: newMessage });

    for await (const chunk of responseStream) {
      onStream(chunk.text);
    }
  } catch (error) {
    console.error("Error calling Gemini API in chat:", error);
    if (error instanceof Error) {
        throw new Error(`Error during chat: ${error.message}`);
    }
    throw new Error("An unknown error occurred during the chat.");
  }
}
