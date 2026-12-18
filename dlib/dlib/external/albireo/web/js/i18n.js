// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

// Texts of the interface in English, French, German, Italian and Spanish; a key missing in
// a language falls back on English.  A text that agrees with a count it shows has one variant
// per plural category of the language, key_one and key_other, from which tn chooses.
const texts = {
  en: {
    newChat: 'New chat', incognito: 'Incognito', incognitoBanner: 'Incognito discussion: nothing is saved in this browser.',
    incognitoStart: 'Start an incognito discussion', search: 'Search discussions', projects: 'Projects',
    newProject: 'New project', discussions: 'Discussions', pinned: 'Pinned', today: 'Today', yesterday: 'Yesterday',
    week: 'Previous 7 days', month: 'Previous 30 days', older: 'Older', noDiscussions: 'No discussions yet',
    noResults: 'No results', settings: 'Settings', api: 'API', about: 'About',
    collapse: 'Hide the side panel',
    role_general: 'General', role_code: 'Code', role_security: 'Cybersecurity', role_embedding: 'RAG',
    roleHint_general: 'Questions, writing, analysis, translation', roleHint_code: 'Programming, review, debugging, tests',
    roleHint_security: 'Security analysis, audits, hardening, incidents',
    roleServedBy: 'Model: {model}', roleShared: 'Served by the general model',
    reasoning: 'Deep reasoning', reasoningHint: 'The model thinks step by step before it answers',
    answerRepeated: 'The answer was stopped: the model was repeating itself.',
    agent: 'Agent', agentHint: 'The model may use tools: calculation, code, documents, files',
    agentNoTools: 'The model of this function cannot call tools',
    agentNeedsReasoning: 'Turn on Deep reasoning first: this model reasons before it calls its tools',
    relayOff: 'Answered here. Click to relay to {model}.',
    relayOn: 'Relayed to {model}, out of this computer. Click to answer here.',
    relayPseudonymized: 'Personal values pseudonymized.',
    relaySubstitutes: 'Answers left pseudonymized (check).',
    relayImagesDescribed: 'Images sent as descriptions.',
    relayNoTools: 'Reserved for the models of this computer',
    relayWebHint: '{model} searches the web for this discussion; its provider bills each search.',
    relayWebPseudonymized: 'Off while Pseudalis pseudonymizes the relay: the searches would look for its substitutes.',
    effort: 'Effort', effortDefault: 'Default', effortDefaultIs: 'Default ({level})',
    effortHint: 'The effort the external model puts into its reasoning and its answer',
    effort_none: 'None', effort_minimal: 'Minimal', effort_low: 'Low', effort_medium: 'Medium', effort_high: 'High',
    effort_xhigh: 'Very high', effort_max: 'Maximum',
    attach: 'Attach files', send: 'Send', stop: 'Stop', placeholder: 'Ask Albireo anything…',
    placeholderProject: 'Ask about {project}…',
    thinking: 'Thinking', thoughtFor: 'Thought for {s}', thoughtBriefly: 'Thought for a moment',
    toolRunning: 'running', toolDone: 'done', toolError: 'error', toolInput: 'Input', toolOutput: 'Result',
    toolPending: 'preparing', toolStopped: 'stopped', preparingContext: 'Preparing the context…',
    replayQuestion: 'Ask this question again at the end of the discussion', justNow: 'just now',
    tool_calculator: 'Calculator', tool_run_javascript: 'JavaScript', tool_search_documents: 'Document search',
    tool_document_outline: 'Document outline', tool_read_document: 'Document reading',
    tool_search_discussions: 'Discussion search', tool_current_datetime: 'Date and time',
    tool_create_file: 'File creation',
    toolHint_calculator: 'Computes an arithmetic expression exactly, percentages included.',
    toolHint_run_javascript: 'Runs JavaScript code in an isolated interpreter without network, for computations and ' +
      'data.',
    toolHint_search_documents: 'Finds the passages of the documents of the discussion and of its project that are ' +
      'closest to a question.',
    toolHint_document_outline: 'Lists the pages, slides, sheets or sections of a document.',
    toolHint_read_document: 'Reads a part of a document: a page, a slide, a sheet or a range of characters.',
    toolHint_search_discussions: 'Finds your earlier discussions that contain some words.',
    toolHint_current_datetime: 'Gives the date, the time and the time zone of this computer.',
    toolHint_create_file: 'Creates a text file, such as code, CSV or Markdown, that you can download.',
    agentHelpTitle: 'How the agent mode works',
    agentHelp: 'With the agent on, the model can call tools while it answers. It computes, runs code, reads your ' +
      'documents and creates files, then answers with their results. Each call shows in the answer with its input, ' +
      'its result and its duration. With a model that can reason, the agent and the web access come with Deep ' +
      'reasoning.',
    web: 'Web', webAccess: 'Web access', webHint: 'The model may search the web and read web pages',
    webNoTools: 'The model of this function cannot call tools, which the web access needs',
    webNeedsReasoning: 'Turn on Deep reasoning first: this model reasons before it searches the web',
    webOffline: 'Albireo works offline: the web access is unavailable',
    webOff: 'The web access is turned off in the settings of the Albireo service',
    webUnavailable: 'The Albireo service gives no web access',
    webHelp: 'With Web on, the model can search Wikipedia and read web pages and PDF files through the Albireo ' +
      'service. It reads only the addresses you write in your questions, those of the results of its searches and ' +
      'the links of the pages it already read. Deep reasoning, Agent and Web start off in every new discussion, ' +
      'and each discussion keeps its own choice.',
    tool_web_search: 'Web search', tool_fetch_page: 'Page reading',
    toolHint_web_search: 'Searches the articles of Wikipedia through the Albireo service and lists the results ' +
      'with their addresses.',
    toolHint_fetch_page: 'Reads, part by part, a web page or a PDF file whose address the discussion holds.',
    webSearchBy: 'Web search: {provider}', provider_wikipedia: 'Wikipedia',
    afterAnswer: 'Available once the answer is written', answering: 'Answering…',
    unreadAnswer: 'New answer, not read yet', scrollStart: 'Go to the start of the discussion',
    scrollEnd: 'Go to the end of the discussion',
    busyElsewhere: 'This discussion is being answered in another tab.',
    copyFailed: 'The text could not be copied to the clipboard.',
    errStorage: 'The browser refused to save the change.',
    errStorageFull: 'The storage of the browser is full, and the change could not be saved.',
    storageDeleted: 'The browser deleted the database of Albireo during this visit. This tab still holds ' +
      '{discussions} and {projects} in memory: save them again before closing or reloading it.',
    storageSaveAgain: 'Save them again',
    storageSavedAgain: '{discussions} and {projects} saved again in the database of the browser.',
    storageClosed: 'The browser closed the database of Albireo and does not open it again ({reason}). Nothing is ' +
      'saved for now; the discussions of this tab stay in its memory: export them before closing it.',
    storageUnopened: 'The database of this browser for {origin} cannot be opened or read ({reason}). The ' +
      'discussions and the projects it holds are not shown, and what this visit writes may not be kept. Albireo ' +
      'deleted nothing.',
    storageExportCopy: 'Export the backup copy',
    storageEmptied: 'The database of this browser lost {discussions} and {projects} that the backup copy of ' +
      'Albireo still holds, last changed on {date}: the browser deleted or rebuilt its database.',
    storageRestore: 'Restore them', storageRestored: '{discussions} and {projects} restored from the backup copy.',
    storageRestoredPartly: '{discussions} and {projects} restored from the backup copy. Copies that could not be ' +
      'read, which stay in it: {count}.',
    storageRestoreFailed: 'The backup copy could not be restored.',
    storageDropCopy: 'Delete the backup copy',
    storageDropCopyText: 'The discussions and the projects that only the backup copy holds will be deleted for good.',
    copyState: 'Backup copy in this browser:', copyHolds: '{discussions}, {projects}, {images}',
    copyUnavailable: 'not available in this browser',
    backupReminder: 'The discussions and the projects are kept in this browser only, which may delete them. Last ' +
      'external backup: {date}. Export them to a file.',
    backupReminderNever: 'The discussions and the projects are kept in this browser only, which may delete them. ' +
      'No external backup was made yet. Export them to a file.',
    backupNow: 'Export now', backupLater: 'Later', backupState: 'Last external backup:', backupNone: 'none yet',
    memoryRewritten: 'Memory rewritten in the language of the interface.',
    storageState: 'Storage of this browser for {origin}:', storagePersistent: 'kept by the browser',
    storageNotPersistent: 'may be cleared by the browser when the disk runs short of space',
    storageUnknown: 'state unknown', storageEstimate: '{used} used of {quota} available',
    storageHint: 'The browser may delete these data when the disk runs short of space. Export them regularly with ' +
      'the button below.',
    readingContext: 'Reading the context… {p}%', copy: 'Copy', copied: 'Copied',
    contextLabel: 'Context',
    contextUse: 'Context of the discussion: {n} tokens of {total} ({p}%), the context of the model, beyond half of ' +
      'which the oldest exchanges are summarized',
    readAloud: 'Read aloud', stopReading: 'Stop reading',
    readAloudFailed: 'The answer cannot be read aloud: {reason}', regenerate: 'Regenerate',
    edit: 'Edit', delete: 'Delete', save: 'Save', cancel: 'Cancel', rename: 'Rename', pin: 'Pin', unpin: 'Unpin',
    moveToProject: 'Move to a project', removeFromProject: 'Remove from the project', exportMarkdown: 'Export as Markdown',
    exportJson: 'Export as JSON', deleteDiscussion: 'Delete this discussion?',
    deleteDiscussionText: 'The discussion "{title}" will be deleted from this browser.',
    exportAnswer: 'Export this answer', deleteQuestion: 'Delete the question and its answer',
    compacting: 'Compressing the discussion…',
    aiNotice: 'Albireo is an AI and can make mistakes.',
    errModelNotFound: 'No model serves this function: activate one in the Models window of Albireo.',
    errContextLength: 'The question does not fit in the context of the model, even shortened.',
    errBinaryContent: 'The request holds bytes that are not text (a NUL character or bytes outside ' +
      'UTF-8): the service refuses it.',
    errUnloaded: 'The model left the engine while it answered: ask again.',
    errService: 'The Albireo service does not answer.',
    errStarting: 'Albireo is starting: ask again in a moment.',
    memoryTab: 'Memory', memoryEnabled: 'Remember the discussions', memoryText: 'What Albireo remembers',
    memoryIntro: 'Albireo keeps short notes about you from your discussions, private discussions excepted, and gives them to the model at the start of each discussion. The notes stay short, to leave the context to the questions.',
    memorySensitive: 'Keep sensitive information',
    memorySensitiveHelp: 'Off by default: the model leaves out health, finances, opinions, identifiers and what concerns other people.',
    memoryEmpty: 'Nothing yet: the notes come from the discussions.', memorySize_one: '{n} word of {max} at most',
    memorySize_other: '{n} words of {max} at most',
    memoryUpdated: 'updated {date}', memoryReset: 'Reset the memory',
    memoryLearned_one: 'Memory updated: {n} new fact about you.',
    memoryLearned_other: 'Memory updated: {n} new facts about you.',
    memoryResetText: 'Albireo forgets its notes, and the discussions so far no longer feed them. The discussions themselves stay.',
    searchProjects: 'Search the projects', searchDiscussions: 'Search the discussions',
    searchMoreProjects: 'Search among the {n} projects…', searchMoreDiscussions: 'Search among the {n} discussions…',
    searchPlaceholder: 'Words, even incomplete…', resultsCount_one: '{n} result', resultsCount_other: '{n} results',
    searchHint: 'Case and accents do not matter, and a word may be incomplete. The titles come first, then the content.',
    found_title: 'Title', found_question: 'In a question', found_answer: 'In an answer', found_messages: 'In the messages',
    found_name: 'Name', found_description: 'Description', found_instructions: 'Instructions',
    found_document: 'In the document {name}', found_discussion: 'In the discussion {name}',
    contextCompacted: 'The oldest exchanges were summarized to fit the context of the model.',
    deleteQuestionTitle: 'Delete this question?',
    deleteQuestionText: 'The question and its answer leave the discussion, with the documents attached to the question.',
    welcome: 'Hello{name}', welcomeSub: 'Your private assistant. Everything runs on this computer, nothing leaves it.',
    contextTrimmed: 'The oldest messages were left out to fit the context of the model.',
    noModel: 'No model is active. Open the Albireo menu in the notification area to download or activate one.',
    serviceDown: 'The Albireo service does not answer.', modelLoading: 'The model is loading…',
    serviceStarting: 'Albireo is starting…',
    instructions: 'Instructions',
    instructionsHelp: 'Given to the model at the start of every discussion of this project. Markdown shows as you ' +
      'type and reaches the model as written.',
    knowledge: 'Knowledge', knowledgeHelp: 'Documents and images the model reads in the discussions of this project.',
    addFiles: 'Add files', projectName: 'Name', description: 'Description', color: 'Color', deleteProject: 'Delete the project',
    deleteProjectText: 'The project "{name}" and its documents will be deleted; its discussions are kept outside of it.',
    projectDiscussions: 'Discussions of the project', startInProject: 'New discussion in this project',
    untitled: 'New discussion', open: 'Open',
    general: 'General', model: 'Generation', data: 'Data', theme: 'Theme', themeAuto: 'System', themeLight: 'Light',
    themeDark: 'Dark', language: 'Language', languageAuto: 'Automatic', yourName: 'Your name',
    yourNameHelp: 'The assistant uses it to address you.', defaultRole: 'Default function',
    temperature: 'Temperature',
    temperatureHelp: 'Lower values give more focused answers, higher values more varied ones. Automatic takes the ' +
      'value the authors of the model advise, or a usual value when they give none.',
    topP: 'Nucleus sampling (top-p)', maxTokens: 'Maximum length of an answer (tokens)', maxTokensAuto: 'automatic',
    topPHelp: 'Each word is chosen among the most likely ones, which together make up this share of the chances. A ' +
      'lower value gives more predictable answers. Automatic takes the value the authors of the model advise, or a ' +
      'usual value when they give none.',
    topK: 'Number of candidate words (top-k)',
    topKHelp: 'Each word is chosen among this number of the most likely words. A small number gives steadier ' +
      'answers, and 1 always takes the most likely word. 0 sets no limit, and automatic takes the value ' +
      'the authors of the model advise, or a usual value when they give none.',
    sendOnEnter: 'Send with Enter, Shift+Enter for a new line', systemPrompt: 'Global instructions',
    systemPromptHelp: 'Given to the model in every discussion, after the instructions of its project, for instance ' +
      'your role or the style you prefer. Markdown shows as you type and reaches the model as written.',
    exportAll: 'Export everything', importAll: 'Import', clearAll: 'Delete all discussions and projects',
    clearAllText: 'Every discussion and every project stored in this browser will be deleted, with the memory, ' +
      'your name and the global instructions.',
    storageUsage: 'Stored in this browser: {discussions}, {projects}, {images} ({size}).',
    imported: '{discussions} and {projects} imported.',
    discussionsCount_one: '{n} discussion', discussionsCount_other: '{n} discussions', projectsCount_one: '{n} project',
    projectsCount_other: '{n} projects', imagesCount_one: '{n} image', imagesCount_other: '{n} images',
    importFailed: 'This file is not an Albireo export.',
    exportFailed: 'The export could not be written: {reason}', exportUser: 'User',
    dbBlocked: 'A tab of an earlier version of Albireo keeps the data of this browser open: close it, then reload ' +
      'this page.',
    tokensCount_one: '{n} token', tokensCount_other: '{n} tokens', vramWorkspace: 'workspace',
    errSpeechUnavailable: 'The speech synthesis or its voices are not installed.',
    errSpeechFailed: 'The speech synthesis failed.',
    errTooManyImages: 'The request carries more images than the service reads at once (16).',
    errImageFormat: 'An image is not a PNG or JPEG file, the formats the service reads.',
    errEngineBusy: 'The model is busy with other images: send the question again in a moment.',
    errBusy: 'The service is reading too many large requests at once: send the question again in a moment.',
    errCopilotToken: 'GitHub Copilot refuses the token of the account: sign in again on the External relay page of ' +
      'the Models window of the Albireo icon.',
    errZipInvalid: 'the file is damaged, or is not the document its name says',
    errZipCompression: 'it uses a compression method that the browser does not read',
    errXmlInvalid: 'its content is damaged (invalid XML)',
    engine: 'Engine', tokensPerSecond: '{n} tokens/s', version: 'Version', 
    memory: 'Memory', processor: 'Processor', models: 'Models', usage: 'Usage over 30 days', requests: 'Requests',
    usageDay: '{date}: {generated}, {read}', tokensGenerated_one: '{n} token generated',
    tokensGenerated_other: '{n} tokens generated', tokensRead_one: '{n} token read', tokensRead_other: '{n} tokens read',
    usageGenerated: 'Tokens generated',
    usageRead: 'Tokens read', usageChart: 'Tokens generated and read per day over the last 30 days',
    tokensIn: 'Tokens read', tokensOut: 'Tokens written', v2ram: 'Extended memory (V²RAM)',
    vramResident: 'on the device', vramHost: 'in system memory', vramStore: 'on disk', 
    tooLarge: '{name} is too large ({size}); the limit is {limit}.', unsupported: '{name}: this format cannot be read.',
    imageTooLarge: 'The image {name} is too large ({size}); the limit for an image is {limit}.',
    tooLargeContent: '{name} cannot be read: its content is too large once decompressed.',
    input_text: 'text', input_image: 'images', input_audio: 'sound', input_video: 'video',
    inputRefused: '{name}: the model of this function ({model}) reads {inputs} only; this file cannot be attached.',
    attachInputs: 'Attach files (the model reads: {inputs})',
    readFailed: '{name} could not be read: {error}', generatedFile: 'File created by the agent', download: 'Download',
    indexing: 'Indexing…', indexingProgress: 'Indexing… {p}%', indexed_one: '{n} passage', indexed_other: '{n} passages',
    indexedWords_one: '{n} passage (by words)', indexedWords_other: '{n} passages (by words)',
    tokensEstimate_one: '≈ {n} token', tokensEstimate_other: '≈ {n} tokens',
    knowledgeWhole: 'About {tokens}: the documents are short enough to be read whole in each discussion.',
    knowledgeSearch: 'About {tokens}: each question receives the passages of the documents closest to it, found by a ' +
      'search, so that the context of the model does not limit the size of the documents.',
    knowledgeNoVectors: 'No embedding model is active: the search uses the words of the documents.',
    legacyFormat: '{name}: this Office format predates 2007; save it as .docx, .xlsx or .pptx.',
    pdfImagesTitle: 'PDF without text',
    pdfImagesText: '{name} contains only images, such as scanned pages. Its text cannot be read without character ' +
      'recognition (OCR), which Albireo does not perform. The file was not added.',
    pdfPagesWithoutText_one: '{name} was added, but one of its {total} pages has no readable text because it ' +
      'contains only images.',
    pdfPagesWithoutText_other: '{name} was added, but {n} of its {total} pages have no readable text because they ' +
      'contain only images.',
    pdfPassword: '{name} is protected by a password and cannot be opened. Remove the password, then attach the file ' +
      'again.',
    pdfInvalid: '{name} is not a valid PDF file, or it is damaged.',
    pdfReader: '{name} cannot be read because this browser cannot run the PDF reader of Albireo. Use a recent ' +
      'version of Microsoft Edge or Google Chrome, then reload the page.',
    searchedDocument: 'searched', removeAttachment: 'Remove this document',
    documentTextShow: 'Show the text read from this document',
    documentTextHelp: 'The text that Albireo extracted from the file and gives to the model, as it was read: the ' +
      'layout of the original is not shown.',
    documentTextParts: 'The lines that start with ## mark its pages, its slides or its sheets.',
    documentTextWhole: 'The model reads it whole.',
    documentTextSearched: 'The model receives the passages closest to each question.',
    documentTextEmpty: 'No text was extracted from this document.',
    documentTextMore_one: '… {n} more word', documentTextMore_other: '… {n} more words',
    documentWords_one: '{n} word', documentWords_other: '{n} words',
    documentPages_one: '{n} page', documentPages_other: '{n} pages',
    documentPagesWithoutText_one: '{n} without readable text',
    documentPagesWithoutText_other: '{n} without readable text',
    indexingDocument: 'Indexing {name} for the search…',
    notAddedImages_one: 'Not added: {names}.', notAddedImages_other: 'Not added: {names}.',
    imagesNotAdded: '{notAdded} The context of a discussion holds at most {max} images; places left in this one: ' +
      '{left}. The images of the oldest exchanges leave the context once the discussion summarizes them, which ' +
      'frees their places.',
    projectImagesNotAdded: '{notAdded} A project holds at most {max} images; places left in this one: {left}.',
    notAddedItems_one: 'Not added: {names}.', notAddedItems_other: '{n} not added: {names}.',
    notAddedItemsAmong: '{n} not added, among them {names}.',
    projectItemsNotAdded: '{notAdded} The knowledge of a project holds at most {max} items, documents and images; ' +
      'places left in this one: {left}.',
    projectItemsCount: 'Items of the knowledge: {n} of {max} at most',
    projectItemsFull: 'The knowledge of this project has reached its limit of {max} items: delete some to add others.',
    replayImagesFull: 'Images of this question: {n}; places left in the context of this discussion: {left} of {max}. ' +
      'The images of the oldest exchanges leave the context once the discussion summarizes them.',
    imagePlaces: 'image places left in the context: {left} of {max}',
    imageCountTitle: 'Images in the context of this discussion, those waiting to be sent included: {n} of {max} at most',
    imageOpen: 'Open the image {name}', removeImage: 'Remove this image', previousImage: 'Previous image',
    nextImage: 'Next image',
    imageOutside: 'Outside the context: this exchange was summarized or left out, and the model no longer receives ' +
      'this image.',
    imageMissing: 'This image is not available in this browser.',
    imageUnreadable: '{name} cannot be read as an image by this browser. Save it as PNG or JPEG, then attach it ' +
      'again.',
    imagesNamed: 'The model of this function ({model}) reads text only: it receives the images of this discussion ' +
      'as their names.',
    pastedImage: 'Pasted image {date}',
    projectImages: 'Images', projectImagesCount: 'Images of the project: {n} of {max} at most',
    knowledgeImagesHelp: 'The model that comes with Albireo describes each image in the language of the interface: ' +
      'the kind of image, its visible text, its elements and its data. The description joins the search of the ' +
      'project, and a model that reads images also receives the image when a question finds its description.',
    imageDescribing: 'Description in progress…', imageDescribed: 'Description ready',
    imageDescriptionFailed: 'Description failed',
    imageDescriptionFailedHint: 'The model could not describe this image: its name stands for its description ' +
      'until a new attempt, made once the model is available or with the Retry button.',
    found_image: 'In the image {name}',
    scanOffer: '{name} contains only images, such as scanned pages, and the model of this function reads images: ' +
      'its pages can be attached as images. Pages: {pages}; image places left in the context of this discussion: ' +
      '{left}.',
    scanFirstPages_one: 'Only page 1 is attached.', scanFirstPages_other: 'The pages attached go from page 1 to page {n}.',
    scanAttach: 'Attach the pages as images',
    scanNoRoom: '{name} contains only images, such as scanned pages. Its pages could be attached as images, but ' +
      'the context of this discussion has no image place left ({max} at most). The images of the oldest exchanges ' +
      'leave the context once the discussion summarizes them.',
    scanPageName: '{name}, page {n}', scanRendering: 'Drawing the pages of {name}…',
    agentLimit: 'The agent stopped after {n} steps.',
    agentRepeats: 'The agent repeated its calls: its tools were stopped for it to answer with the results it had.',
    agentSearchLimit: 'The agent reached its {n} searches: its tools were stopped for it to answer with the results ' +
      'it had.',
    toolSkipped: 'not run',
    aboutText: 'Albireo Community Edition runs language models locally, on the processor, the graphics processor or the neural processor of this computer, based on the open source Dlib-Transformer-extensions library.',
    thirdParty: 'Third-party components', apiDocs: 'Interface documentation', close: 'Close', confirm: 'Confirm',
    licensesTitle: 'Components and licenses',
    licensesIntro: 'Albireo works without network: the libraries, programs and models it relies on are installed ' +
      'with it. Here they are, with their versions and their licenses.',
    licensesWeb: 'Web application', licensesWebHelp: 'The libraries of this interface, served by the local service.',
    licensesPrograms: 'Programs and engines',
    licensesProgramsHelp: 'The components of the service and the runtimes of the engines, as the installation ' +
      'provides them.',
    licensesProgramsNone: 'The license texts of the programs and engines come with the installation. This copy of ' +
      'Albireo has none, as in a development build.',
    licensesModels: 'Models',
    licensesModelsHelp: 'Each model is distributed under the license of its publisher, as its entry in the catalog ' +
      'states it.',
    licensesModelsNone: 'No model is installed.', licenseComponent: 'Component', licenseVersion: 'Version',
    licenseRole: 'Role', licenseName: 'License', licenseModel: 'Model', licensePublisher: 'Publisher',
    licenseFunctions: 'Functions', licenseShow: 'License text', licenseLoading: 'Loading…',
    licenseReadFailed: 'The license text could not be read.', licenseSource: 'Source',
    licenseNotStated: 'Not stated: see the source of the file', licensePublicDomain: 'Public domain',
    component_marked: 'Turns the Markdown of the answers into a page',
    component_dompurify: 'Removes from the answers the HTML that could run code',
    component_highlight: 'Colors the code of the answers', component_katex: 'Draws the mathematical formulas',
    component_pdfjs: 'Reads the text of PDF documents',
    component_cmaps: 'Gives the text of the Chinese, Japanese and Korean fonts of PDF documents',
    component_swagger: 'Shows the interactive documentation of the interface',
    program_albireo: 'The service, the icon of the notification area and this interface',
    program_dlib: 'Inference engine and library of the models',
    program_mbedtls: 'Encryption of the local HTTPS server, and signatures',
    program_httplib: 'Local web server and downloads', program_zlib: 'Data compression',
    program_sqlite: 'Database of the service', program_openvino: 'Engine for Intel processors, graphics cards and NPUs',
    program_cuda: 'Runtime of NVIDIA graphics cards', program_cudnn: 'Neural network library of NVIDIA',
    program_libpng: 'Reading of the PNG images by the engines',
    program_libjpeg: 'Reading of the JPEG images by the engines',
    program_pico: 'Reading of the answers aloud, with its voices of six languages',
    program_runtime: 'Runtime of an engine',
    errorPrefix: 'Error: {message}', retry: 'Retry', cancelled: 'Stopped.', emptyAnswer: '(no answer)',
    newProjectDiscussion: 'New discussion in {name}',
    moveTo: 'Move to', none: 'None', searchIn: 'Search in the discussions', 
    suggest_general_1: 'Explain a concept|How does public key cryptography work, with a simple analogy?',
    suggest_general_2: 'Write|Draft a clear and polite email to postpone a meeting to next week.',
    suggest_general_3: 'Summarize|Summarize the attached document in five key points.',
    suggest_general_4: 'Plan|Prepare a two-week plan to learn the basics of statistics.',
    suggest_code_1: 'Review code|Review this function and point out bugs and risky constructs.',
    suggest_code_2: 'Write a function|Write a C++14 function that parses an ISO 8601 date.',
    suggest_code_3: 'Explain an error|Explain this compiler error and how to fix it.',
    suggest_code_4: 'Write tests|Write unit tests covering the edge cases of a string tokenizer.',
    suggest_security_1: 'Analyze a log|Analyze these authentication logs and spot suspicious activity.',
    suggest_security_2: 'Harden|List the hardening steps for a Windows 11 workstation used for development.',
    suggest_security_3: 'Threat model|Build a threat model for a web application with a REST interface.',
    suggest_security_4: 'Incident|Write an incident response checklist for a ransomware infection.'
  },
  fr: {
    newChat: 'Nouvelle discussion', incognito: 'Navigation privée', incognitoBanner: 'Discussion privée : rien n\'est enregistré dans ce navigateur.',
    incognitoStart: 'Démarrer une discussion privée', search: 'Rechercher dans les discussions', projects: 'Projets',
    newProject: 'Nouveau projet', discussions: 'Discussions', pinned: 'Épinglées', today: 'Aujourd\'hui', yesterday: 'Hier',
    week: '7 derniers jours', month: '30 derniers jours', older: 'Plus anciennes', noDiscussions: 'Aucune discussion',
    noResults: 'Aucun résultat', settings: 'Paramètres', api: 'API', about: 'À propos',
    collapse: 'Masquer le panneau latéral',
    role_general: 'Général', role_code: 'Code', role_security: 'Cybersécurité', role_embedding: 'RAG',
    roleHint_general: 'Questions, rédaction, analyse, traduction', roleHint_code: 'Programmation, revue, débogage, tests',
    roleHint_security: 'Analyse de sécurité, audits, durcissement, incidents',
    roleServedBy: 'Modèle : {model}', roleShared: 'Assuré par le modèle général',
    reasoning: 'Raisonnement approfondi', reasoningHint: 'Le modèle réfléchit étape par étape avant de répondre',
    answerRepeated: 'Réponse arrêtée : le modèle se répétait.',
    agent: 'Agent', agentHint: 'Le modèle peut utiliser des outils : calcul, code, documents, fichiers',
    agentNoTools: 'Le modèle de cette fonction ne peut pas appeler d\'outils',
    agentNeedsReasoning: 'Activez d\'abord le raisonnement approfondi : ce modèle raisonne avant d\'appeler ses ' +
      'outils',
    relayOff: 'Réponse locale. Cliquer pour relayer vers {model}.',
    relayOn: 'Relayée vers {model}, hors de cet ordinateur. Cliquer pour répondre ici.',
    relayPseudonymized: 'Valeurs personnelles pseudonymisées.',
    relaySubstitutes: 'Réponses laissées pseudonymisées (vérification).',
    relayImagesDescribed: 'Images envoyées en description.',
    relayNoTools: 'Réservé aux modèles de cet ordinateur',
    relayWebHint: '{model} cherche sur le web pour cette discussion ; son fournisseur facture chaque recherche.',
    relayWebPseudonymized: 'Inactif tant que Pseudalis pseudonymise le relais : les recherches porteraient sur ses substituts.',
    effort: 'Effort', effortDefault: 'Par défaut', effortDefaultIs: 'Par défaut ({level})',
    effortHint: 'L\'effort que le modèle externe met dans sa réflexion et sa réponse',
    effort_none: 'Aucun', effort_minimal: 'Minimal', effort_low: 'Faible', effort_medium: 'Moyen', effort_high: 'Élevé',
    effort_xhigh: 'Très élevé', effort_max: 'Maximal',
    attach: 'Joindre des fichiers', send: 'Envoyer', stop: 'Arrêter', placeholder: 'Posez votre question à Albireo…',
    placeholderProject: 'Une question sur {project}…',
    thinking: 'Réflexion', thoughtFor: 'Réflexion de {s}', thoughtBriefly: 'Réflexion brève',
    toolRunning: 'en cours', toolDone: 'terminé', toolError: 'erreur', toolInput: 'Entrée', toolOutput: 'Résultat',
    toolPending: 'préparation', toolStopped: 'arrêté', preparingContext: 'Préparation du contexte…',
    replayQuestion: 'Reposer cette question à la fin de la discussion', justNow: 'à l\'instant',
    tool_calculator: 'Calculatrice', tool_run_javascript: 'JavaScript', tool_search_documents: 'Recherche documentaire',
    tool_document_outline: 'Plan d\'un document', tool_read_document: 'Lecture d\'un document',
    tool_search_discussions: 'Recherche dans les discussions', tool_current_datetime: 'Date et heure',
    tool_create_file: 'Création de fichier',
    toolHint_calculator: 'Calcule exactement une expression arithmétique, pourcentages compris.',
    toolHint_run_javascript: 'Exécute du code JavaScript dans un interpréteur isolé, sans réseau, pour les calculs ' +
      'et les données.',
    toolHint_search_documents: 'Trouve les passages des documents de la discussion et de son projet les plus proches ' +
      'd\'une question.',
    toolHint_document_outline: 'Liste les pages, diapositives, feuilles ou sections d\'un document.',
    toolHint_read_document: 'Lit une partie d\'un document : une page, une diapositive, une feuille ou une plage de ' +
      'caractères.',
    toolHint_search_discussions: 'Retrouve vos discussions précédentes qui contiennent certains mots.',
    toolHint_current_datetime: 'Donne la date, l\'heure et le fuseau horaire de cet ordinateur.',
    toolHint_create_file: 'Crée un fichier texte, par exemple du code, un CSV ou du Markdown, que vous pouvez ' +
      'télécharger.',
    agentHelpTitle: 'Fonctionnement du mode agent',
    agentHelp: 'Avec l\'agent activé, le modèle peut appeler des outils pendant sa réponse. Il calcule, exécute du ' +
      'code, lit vos documents et crée des fichiers, puis répond à partir de leurs résultats. Chaque appel apparaît ' +
      'dans la réponse avec son entrée, son résultat et sa durée. Avec un modèle qui sait raisonner, l\'agent et ' +
      'l\'accès au Web s\'activent avec le raisonnement approfondi.',
    web: 'Web', webAccess: 'Accès au Web', webHint: 'Le modèle peut chercher sur le Web et lire des pages Web',
    webNoTools: 'Le modèle de cette fonction ne peut pas appeler d\'outils, ce que demande l\'accès au Web',
    webNeedsReasoning: 'Activez d\'abord le raisonnement approfondi : ce modèle raisonne avant de chercher sur ' +
      'le Web',
    webOffline: 'Albireo fonctionne hors ligne : l\'accès au Web est indisponible',
    webOff: 'L\'accès au Web est désactivé dans les paramètres du service Albireo',
    webUnavailable: 'Le service Albireo ne donne pas d\'accès au Web',
    webHelp: 'Avec le Web activé, le modèle peut chercher dans Wikipédia et lire des pages Web et des fichiers PDF ' +
      'par le service Albireo. Il ne lit que les adresses que vous écrivez dans vos questions, celles des ' +
      'résultats de ses recherches et les liens des pages qu\'il a déjà lues. Le raisonnement approfondi, l\'agent ' +
      'et le Web sont désactivés au début de chaque nouvelle discussion, et chaque discussion garde son propre choix.',
    tool_web_search: 'Recherche Web', tool_fetch_page: 'Lecture d\'une page',
    toolHint_web_search: 'Cherche dans les articles de Wikipédia par le service Albireo et liste les résultats ' +
      'avec leurs adresses.',
    toolHint_fetch_page: 'Lit, partie par partie, une page Web ou un fichier PDF dont la discussion contient ' +
      'l\'adresse.',
    webSearchBy: 'Recherche Web : {provider}', provider_wikipedia: 'Wikipédia',
    afterAnswer: 'Disponible une fois la réponse écrite', answering: 'Réponse en cours…',
    unreadAnswer: 'Nouvelle réponse, pas encore lue', scrollStart: 'Aller au début de la discussion',
    scrollEnd: 'Aller à la fin de la discussion',
    busyElsewhere: 'Cette discussion reçoit une réponse dans un autre onglet.',
    copyFailed: 'Le texte n\'a pas pu être copié dans le presse-papiers.',
    errStorage: 'Le navigateur a refusé d\'enregistrer la modification.',
    errStorageFull: 'Le stockage du navigateur est plein, et la modification n\'a pas pu être enregistrée.',
    storageDeleted: 'Le navigateur a supprimé la base de données d\'Albireo pendant cette visite. Cet onglet garde ' +
      'encore en mémoire {discussions} et {projects} : réenregistrez-les avant de le fermer ou de le recharger.',
    storageSaveAgain: 'Les réenregistrer',
    storageSavedAgain: '{discussions} et {projects} réenregistrés dans la base de données du navigateur.',
    storageClosed: 'Le navigateur a fermé la base de données d\'Albireo et ne la rouvre pas ({reason}). Rien n\'est ' +
      'enregistré pour l\'instant ; les discussions de cet onglet restent dans sa mémoire : exportez-les avant ' +
      'de le fermer.',
    storageUnopened: 'La base de données de ce navigateur pour {origin} ne s\'ouvre pas ou ne se lit pas ({reason}). ' +
      'Les discussions et les projets qu\'elle contient ne s\'affichent pas, et ce que cette visite écrit peut ' +
      'ne pas être conservé. Albireo n\'a rien supprimé.',
    storageExportCopy: 'Exporter la copie de secours',
    storageEmptied: 'La base de données de ce navigateur a perdu {discussions} et {projects} que la copie de ' +
      'secours d\'Albireo contient encore, modifiés pour la dernière fois le {date} : le navigateur a supprimé ou ' +
      'recréé sa base.',
    storageRestore: 'Les restaurer',
    storageRestored: '{discussions} et {projects} restaurés depuis la copie de secours.',
    storageRestoredPartly: '{discussions} et {projects} restaurés depuis la copie de secours. Copies illisibles, ' +
      'qui y restent : {count}.',
    storageRestoreFailed: 'La copie de secours n\'a pas pu être restaurée.',
    storageDropCopy: 'Supprimer la copie de secours',
    storageDropCopyText: 'Les discussions et les projets que seule la copie de secours contient seront supprimés ' +
      'définitivement.',
    copyState: 'Copie de secours dans ce navigateur :', copyHolds: '{discussions}, {projects}, {images}',
    copyUnavailable: 'indisponible dans ce navigateur',
    backupReminder: 'Les discussions et les projets ne sont conservés que dans ce navigateur, qui peut les effacer. ' +
      'Dernière sauvegarde externe : {date}. Exportez-les dans un fichier.',
    backupReminderNever: 'Les discussions et les projets ne sont conservés que dans ce navigateur, qui peut les ' +
      'effacer. Aucune sauvegarde externe n\'a encore été faite. Exportez-les dans un fichier.',
    backupNow: 'Exporter maintenant', backupLater: 'Plus tard', backupState: 'Dernière sauvegarde externe :',
    backupNone: 'aucune pour l\'instant',
    memoryRewritten: 'Mémoire réécrite dans la langue de l\'interface.',
    storageState: 'Stockage de ce navigateur pour {origin} :', storagePersistent: 'conservé par le navigateur',
    storageNotPersistent: 'peut être effacé par le navigateur quand le disque manque de place',
    storageUnknown: 'état inconnu', storageEstimate: '{used} utilisés sur {quota} disponibles',
    storageHint: 'Le navigateur peut effacer ces données quand le disque manque de place. Exportez-les ' +
      'régulièrement avec le bouton ci-dessous.',
    readingContext: 'Lecture du contexte… {p} %', copy: 'Copier', copied: 'Copié',
    contextLabel: 'Contexte',
    contextUse: 'Contexte de la discussion : {n} jetons sur {total} ({p} %), le contexte du modèle, au-delà de la ' +
      'moitié duquel les échanges les plus anciens sont résumés',
    readAloud: 'Lire à voix haute', stopReading: 'Arrêter la lecture',
    readAloudFailed: 'La réponse ne peut pas être lue à voix haute : {reason}', regenerate: 'Régénérer',
    edit: 'Modifier', delete: 'Supprimer', save: 'Enregistrer', cancel: 'Annuler', rename: 'Renommer', pin: 'Épingler',
    unpin: 'Détacher', moveToProject: 'Déplacer vers un projet', removeFromProject: 'Retirer du projet',
    exportMarkdown: 'Exporter en Markdown', exportJson: 'Exporter en JSON', deleteDiscussion: 'Supprimer cette discussion ?',
    deleteDiscussionText: 'La discussion « {title} » sera supprimée de ce navigateur.',
    exportAnswer: 'Exporter cette réponse', deleteQuestion: 'Supprimer la question et sa réponse',
    compacting: 'Compression de la discussion…',
    aiNotice: 'Albireo est une IA et peut commettre des erreurs.',
    errModelNotFound: 'Aucun modèle ne sert cette fonction : activez-en un dans la fenêtre Modèles d\'Albireo.',
    errContextLength: 'La question ne tient pas dans le contexte du modèle, même raccourcie.',
    errBinaryContent: 'La requête contient des octets qui ne sont pas du texte (un caractère NUL ou des ' +
      'octets hors de l\'UTF-8) : le service la refuse.',
    errUnloaded: 'Le modèle a quitté le moteur pendant sa réponse : posez la question à nouveau.',
    errService: 'Le service Albireo ne répond pas.',
    errStarting: 'Albireo démarre : posez la question dans un instant.',
    memoryTab: 'Mémoire', memoryEnabled: 'Mémoriser les discussions', memoryText: 'Ce dont Albireo se souvient',
    memoryIntro: 'Albireo garde de courtes notes sur vous à partir de vos discussions, hors discussions privées, et les donne au modèle au début de chaque discussion. Elles restent courtes pour laisser le contexte aux questions.',
    memorySensitive: 'Retenir les informations sensibles',
    memorySensitiveHelp: 'Désactivé par défaut : le modèle écarte la santé, les finances, les opinions, les identifiants et ce qui concerne d\'autres personnes.',
    memoryEmpty: 'Rien pour l\'instant : les notes viennent des discussions.', memorySize_one: '{n} mot sur {max} au plus',
    memorySize_other: '{n} mots sur {max} au plus',
    memoryUpdated: 'mise à jour le {date}', memoryReset: 'Réinitialiser la mémoire',
    memoryLearned_one: 'Mémoire mise à jour : {n} nouvelle information vous concernant.',
    memoryLearned_other: 'Mémoire mise à jour : {n} nouvelles informations vous concernant.',
    memoryResetText: 'Albireo oublie ses notes, et les discussions passées ne les alimentent plus. Les discussions elles-mêmes restent.',
    searchProjects: 'Rechercher dans les projets', searchDiscussions: 'Rechercher dans les discussions',
    searchMoreProjects: 'Rechercher parmi les {n} projets…', searchMoreDiscussions: 'Rechercher parmi les {n} discussions…',
    searchPlaceholder: 'Mots, même incomplets…', resultsCount_one: '{n} résultat', resultsCount_other: '{n} résultats',
    searchHint: 'La casse et les accents sont ignorés, et un mot peut être incomplet. Les titres passent en premier, puis le contenu.',
    found_title: 'Titre', found_question: 'Dans une question', found_answer: 'Dans une réponse',
    found_messages: 'Dans les messages', found_name: 'Nom', found_description: 'Description',
    found_instructions: 'Instructions', found_document: 'Dans le document « {name} »',
    found_discussion: 'Dans la discussion « {name} »',
    contextCompacted: 'Les échanges les plus anciens ont été résumés pour tenir dans le contexte du modèle.',
    deleteQuestionTitle: 'Supprimer cette question ?',
    deleteQuestionText: 'La question et sa réponse quittent la discussion, avec les documents joints à la question.',
    welcome: 'Bonjour{name}', welcomeSub: 'Votre assistant privé. Tout s\'exécute sur cet ordinateur, rien n\'en sort.',
    contextTrimmed: 'Les messages les plus anciens ont été écartés pour tenir dans le contexte du modèle.',
    noModel: 'Aucun modèle n\'est actif. Ouvrez le menu Albireo de la zone de notification pour en télécharger ou en activer un.',
    serviceDown: 'Le service Albireo ne répond pas.', modelLoading: 'Chargement du modèle…',
    serviceStarting: 'Démarrage d\'Albireo…',
    instructions: 'Instructions',
    instructionsHelp: 'Données au modèle au début de chaque discussion de ce projet. Le Markdown s\'affiche pendant ' +
      'la saisie et parvient tel quel au modèle.',
    knowledge: 'Connaissances', knowledgeHelp: 'Documents et images que le modèle lit dans les discussions de ce projet.',
    addFiles: 'Ajouter des fichiers', projectName: 'Nom', description: 'Description', color: 'Couleur',
    deleteProject: 'Supprimer le projet',
    deleteProjectText: 'Le projet « {name} » et ses documents seront supprimés ; ses discussions sont conservées hors projet.',
    projectDiscussions: 'Discussions du projet', startInProject: 'Nouvelle discussion dans ce projet',
    untitled: 'Nouvelle discussion', open: 'Ouvrir',
    general: 'Général', model: 'Génération', data: 'Données', theme: 'Thème', themeAuto: 'Système', themeLight: 'Clair',
    themeDark: 'Sombre', language: 'Langue', languageAuto: 'Automatique', yourName: 'Votre nom',
    yourNameHelp: 'L\'assistant l\'utilise pour s\'adresser à vous.', defaultRole: 'Fonction par défaut',
    temperature: 'Température',
    temperatureHelp: 'Une valeur basse donne des réponses plus ciblées, une valeur haute des réponses plus ' +
      'variées. Automatique prend la valeur que conseillent les auteurs du modèle, ou une valeur usuelle s\'ils ' +
      'n\'en donnent pas.',
    topP: 'Échantillonnage par noyau (top-p)', maxTokens: 'Longueur maximale d\'une réponse (jetons)', maxTokensAuto: 'automatique',
    topPHelp: 'Chaque mot est choisi parmi les plus probables, qui réunissent ensemble cette part des chances. Une ' +
      'valeur basse donne des réponses plus prévisibles. Automatique prend la valeur que conseillent les auteurs ' +
      'du modèle, ou une valeur usuelle s\'ils n\'en donnent pas.',
    topK: 'Nombre de mots candidats (top-k)',
    topKHelp: 'Chaque mot est choisi parmi ce nombre de mots les plus probables. Un petit nombre donne des réponses ' +
      'plus régulières, et 1 prend toujours le mot le plus probable. 0 ne fixe aucune limite, et automatique prend ' +
      'la valeur que conseillent les auteurs du modèle, ou une valeur usuelle s\'ils n\'en donnent pas.',
    sendOnEnter: 'Envoyer avec Entrée, Maj+Entrée pour aller à la ligne', systemPrompt: 'Instructions globales',
    systemPromptHelp: 'Données au modèle dans chaque discussion, après les instructions de son projet, par exemple ' +
      'votre fonction ou le style que vous préférez. Le Markdown s\'affiche pendant la saisie et parvient tel quel ' +
      'au modèle.',
    exportAll: 'Tout exporter', importAll: 'Importer', clearAll: 'Supprimer toutes les discussions et tous les projets',
    clearAllText: 'Toutes les discussions et tous les projets enregistrés dans ce navigateur seront supprimés, ' +
      'avec la mémoire, votre nom et les instructions globales.',
    storageUsage: 'Enregistrés dans ce navigateur : {discussions}, {projects}, {images} ({size}).',
    imported: '{discussions} et {projects} importés.',
    discussionsCount_one: '{n} discussion', discussionsCount_other: '{n} discussions', projectsCount_one: '{n} projet',
    projectsCount_other: '{n} projets', imagesCount_one: '{n} image', imagesCount_other: '{n} images',
    importFailed: 'Ce fichier n\'est pas un export Albireo.',
    exportFailed: 'L\'export n\'a pas pu être écrit : {reason}', exportUser: 'Utilisateur',
    dbBlocked: 'Un onglet d\'une version précédente d\'Albireo garde ouvertes les données de ce navigateur : ' +
      'fermez-le, puis rechargez cette page.',
    tokensCount_one: '{n} jeton', tokensCount_other: '{n} jetons', vramWorkspace: 'espace de travail',
    errSpeechUnavailable: 'La synthèse vocale ou ses voix ne sont pas installées.',
    errSpeechFailed: 'La synthèse vocale a échoué.',
    errTooManyImages: 'La requête contient plus d\'images que le service n\'en lit à la fois (16).',
    errImageFormat: 'Une image n\'est pas un fichier PNG ou JPEG, les formats que lit le service.',
    errEngineBusy: 'Le modèle est occupé par d\'autres images : envoyez de nouveau la question dans un instant.',
    errBusy: 'Le service lit trop de grandes requêtes à la fois : envoyez de nouveau la question dans un instant.',
    errCopilotToken: 'GitHub Copilot refuse le jeton du compte : reconnectez-vous depuis la page Relais externe de ' +
      'la fenêtre Modèles de l\'icône d\'Albireo.',
    errZipInvalid: 'le fichier est endommagé, ou n\'est pas le document qu\'indique son nom',
    errZipCompression: 'il utilise une méthode de compression que le navigateur ne lit pas',
    errXmlInvalid: 'son contenu est endommagé (XML non valide)',
    engine: 'Moteur', tokensPerSecond: '{n} jetons/s', version: 'Version', 
    memory: 'Mémoire', processor: 'Processeur', models: 'Modèles', usage: 'Utilisation sur 30 jours', requests: 'Requêtes',
    usageDay: '{date} : {generated}, {read}', tokensGenerated_one: '{n} jeton généré',
    tokensGenerated_other: '{n} jetons générés', tokensRead_one: '{n} jeton lu', tokensRead_other: '{n} jetons lus',
    usageGenerated: 'Jetons générés',
    usageRead: 'Jetons lus', usageChart: 'Jetons générés et lus par jour sur les 30 derniers jours',
    tokensIn: 'Jetons lus', tokensOut: 'Jetons écrits', v2ram: 'Mémoire étendue (V²RAM)',
    vramResident: 'sur le périphérique', vramHost: 'en mémoire système', vramStore: 'sur disque', 
    tooLarge: '{name} est trop volumineux ({size}) ; la limite est de {limit}.', unsupported: '{name} : ce format ne peut pas être lu.',
    imageTooLarge: 'L\'image {name} est trop volumineuse ({size}) ; la limite d\'une image est de {limit}.',
    tooLargeContent: '{name} ne peut pas être lu : son contenu est trop volumineux une fois décompressé.',
    input_text: 'texte', input_image: 'images', input_audio: 'son', input_video: 'vidéo',
    inputRefused: '{name} : le modèle de cette fonction ({model}) ne lit que : {inputs} ; ce fichier ne peut pas être joint.',
    attachInputs: 'Joindre des fichiers (le modèle lit : {inputs})',
    readFailed: '{name} n\'a pas pu être lu : {error}', generatedFile: 'Fichier créé par l\'agent', download: 'Télécharger',
    indexing: 'Indexation…', indexingProgress: 'Indexation… {p} %', indexed_one: '{n} passage',
    indexed_other: '{n} passages', indexedWords_one: '{n} passage (par mots)', indexedWords_other: '{n} passages (par mots)',
    tokensEstimate_one: '≈ {n} jeton', tokensEstimate_other: '≈ {n} jetons',
    knowledgeWhole: 'Environ {tokens} : les documents sont assez courts pour être lus en entier dans chaque ' +
      'discussion.',
    knowledgeSearch: 'Environ {tokens} : chaque question reçoit les passages des documents les plus proches d\'elle, ' +
      'trouvés par une recherche, si bien que le contexte du modèle ne limite pas la taille des documents.',
    knowledgeNoVectors: 'Aucun modèle d\'embeddings n\'est actif : la recherche porte sur les mots des documents.',
    legacyFormat: '{name} : ce format Office est antérieur à 2007 ; enregistrez-le en .docx, .xlsx ou .pptx.',
    pdfImagesTitle: 'PDF sans texte',
    pdfImagesText: '{name} ne contient que des images, comme des pages numérisées. Son texte ne peut pas être lu ' +
      'sans reconnaissance optique de caractères (OCR), qu\'Albireo n\'effectue pas. Le fichier n\'a pas été ajouté.',
    pdfPagesWithoutText_one: '{name} a été ajouté, mais une de ses {total} pages n\'a pas de texte lisible, car elle ' +
      'ne contient que des images.',
    pdfPagesWithoutText_other: '{name} a été ajouté, mais {n} de ses {total} pages n\'ont pas de texte lisible, car ' +
      'elles ne contiennent que des images.',
    pdfPassword: '{name} est protégé par un mot de passe et ne peut pas être ouvert. Retirez le mot de passe, puis ' +
      'joignez de nouveau le fichier.',
    pdfInvalid: '{name} n\'est pas un fichier PDF valide, ou il est endommagé.',
    pdfReader: '{name} ne peut pas être lu, car ce navigateur ne peut pas exécuter le lecteur PDF d\'Albireo. ' +
      'Utilisez une version récente de Microsoft Edge ou de Google Chrome, puis rechargez la page.',
    searchedDocument: 'consulté par recherche', removeAttachment: 'Retirer ce document',
    documentTextShow: 'Afficher le texte lu dans ce document',
    documentTextHelp: 'Le texte qu\'Albireo a extrait du fichier et qu\'il donne au modèle, tel qu\'il a été lu : ' +
      'la mise en page de l\'original n\'apparaît pas.',
    documentTextParts: 'Les lignes qui commencent par ## marquent ses pages, ses diapositives ou ses feuilles.',
    documentTextWhole: 'Le modèle le lit en entier.',
    documentTextSearched: 'Le modèle reçoit les passages les plus proches de chaque question.',
    documentTextEmpty: 'Aucun texte n\'a été extrait de ce document.',
    documentTextMore_one: '… {n} mot de plus', documentTextMore_other: '… {n} mots de plus',
    documentWords_one: '{n} mot', documentWords_other: '{n} mots',
    documentPages_one: '{n} page', documentPages_other: '{n} pages',
    documentPagesWithoutText_one: '{n} sans texte lisible', documentPagesWithoutText_other: '{n} sans texte lisible',
    indexingDocument: 'Indexation de {name} pour la recherche…',
    notAddedImages_one: 'Non ajoutée : {names}.', notAddedImages_other: 'Non ajoutées : {names}.',
    imagesNotAdded: '{notAdded} Le contexte d\'une discussion contient au plus {max} images ; places restantes dans ' +
      'celle-ci : {left}. Les images des échanges les plus anciens quittent le contexte une fois que la discussion ' +
      'les résume, ce qui libère leurs places.',
    projectImagesNotAdded: '{notAdded} Un projet contient au plus {max} images ; places restantes dans celui-ci : ' +
      '{left}.',
    notAddedItems_one: 'Non ajouté : {names}.', notAddedItems_other: '{n} non ajoutés : {names}.',
    notAddedItemsAmong: '{n} non ajoutés, dont {names}.',
    projectItemsNotAdded: '{notAdded} Les connaissances d\'un projet contiennent au plus {max} éléments, ' +
      'documents et images ; places restantes dans celui-ci : {left}.',
    projectItemsCount: 'Éléments des connaissances : {n} sur {max} au plus',
    projectItemsFull: 'Les connaissances de ce projet ont atteint leur limite de {max} éléments : supprimez-en ' +
      'pour en ajouter d\'autres.',
    replayImagesFull: 'Images de cette question : {n} ; places restantes dans le contexte de cette discussion : ' +
      '{left} sur {max}. Les images des échanges les plus anciens quittent le contexte une fois que la discussion ' +
      'les résume.',
    imagePlaces: 'places d\'images restantes dans le contexte : {left} sur {max}',
    imageCountTitle: 'Images dans le contexte de cette discussion, celles en attente d\'envoi comprises : {n} sur ' +
      '{max} au plus',
    imageOpen: 'Ouvrir l\'image {name}', removeImage: 'Retirer cette image', previousImage: 'Image précédente',
    nextImage: 'Image suivante',
    imageOutside: 'Hors du contexte : cet échange a été résumé ou écarté, et le modèle ne reçoit plus cette image.',
    imageMissing: 'Cette image n\'est pas disponible dans ce navigateur.',
    imageUnreadable: 'Ce navigateur ne peut pas lire {name} comme une image. Enregistrez-la en PNG ou en JPEG, ' +
      'puis joignez-la de nouveau.',
    imagesNamed: 'Le modèle de cette fonction ({model}) ne lit que du texte : il reçoit les images de cette ' +
      'discussion sous la forme de leurs noms.',
    pastedImage: 'Image collée {date}',
    projectImages: 'Images', projectImagesCount: 'Images du projet : {n} sur {max} au plus',
    knowledgeImagesHelp: 'Le modèle livré avec Albireo décrit chaque image dans la langue de l\'interface : le type ' +
      'd\'image, son texte visible, ses éléments et ses données. La description rejoint la recherche du projet, et ' +
      'un modèle qui lit les images reçoit aussi l\'image quand une question trouve sa description.',
    imageDescribing: 'Description en cours…', imageDescribed: 'Description prête',
    imageDescriptionFailed: 'Échec de la description',
    imageDescriptionFailedHint: 'Le modèle n\'a pas pu décrire cette image : son nom tient lieu de description ' +
      'jusqu\'à une nouvelle tentative, faite dès que le modèle est disponible ou avec le bouton Réessayer.',
    found_image: 'Dans l\'image « {name} »',
    scanOffer: '{name} ne contient que des images, comme des pages numérisées, et le modèle de cette fonction lit ' +
      'les images : ses pages peuvent être jointes comme images. Pages : {pages} ; places d\'images restantes dans ' +
      'le contexte de cette discussion : {left}.',
    scanFirstPages_one: 'Seule la page 1 est jointe.',
    scanFirstPages_other: 'Les pages jointes vont de la page 1 à la page {n}.',
    scanAttach: 'Joindre les pages comme images',
    scanNoRoom: '{name} ne contient que des images, comme des pages numérisées. Ses pages pourraient être jointes ' +
      'comme images, mais le contexte de cette discussion n\'a plus de place d\'image ({max} au plus). Les images ' +
      'des échanges les plus anciens quittent le contexte une fois que la discussion les résume.',
    scanPageName: '{name}, page {n}', scanRendering: 'Rendu des pages de {name}…',
    agentLimit: 'L\'agent s\'est arrêté après {n} étapes.',
    agentRepeats: 'L\'agent répétait ses appels : ses outils ont été arrêtés pour qu\'il réponde avec les résultats ' +
      'obtenus.',
    agentSearchLimit: 'L\'agent a atteint ses {n} recherches : ses outils ont été arrêtés pour qu\'il réponde avec ' +
      'les résultats obtenus.',
    toolSkipped: 'non exécuté',
    aboutText: 'Albireo Community Edition exécute des modèles de langage localement, sur le processeur, le processeur graphique ou le processeur neuronal de cet ordinateur, en reposant sur la bibliothèque open source Dlib-Transformer-extensions.',
    thirdParty: 'Composants tiers', apiDocs: 'Documentation de l\'interface', close: 'Fermer', confirm: 'Confirmer',
    licensesTitle: 'Composants et licences',
    licensesIntro: 'Albireo fonctionne sans réseau : les bibliothèques, les programmes et les modèles sur lesquels ' +
      'il repose sont installés avec lui. Les voici, avec leurs versions et leurs licences.',
    licensesWeb: 'Application web',
    licensesWebHelp: 'Les bibliothèques de cette interface, servies par le service local.',
    licensesPrograms: 'Programmes et moteurs',
    licensesProgramsHelp: 'Les composants du service et les environnements d\'exécution des moteurs, tels que ' +
      'l\'installation les fournit.',
    licensesProgramsNone: 'Les textes des licences des programmes et des moteurs sont fournis avec l\'installation. ' +
      'Cette copie d\'Albireo n\'en contient pas, comme une version de développement.',
    licensesModels: 'Modèles',
    licensesModelsHelp: 'Chaque modèle est distribué sous la licence de son éditeur, telle que l\'indique son entrée ' +
      'du catalogue.',
    licensesModelsNone: 'Aucun modèle n\'est installé.', licenseComponent: 'Composant', licenseVersion: 'Version',
    licenseRole: 'Rôle', licenseName: 'Licence', licenseModel: 'Modèle', licensePublisher: 'Éditeur',
    licenseFunctions: 'Fonctions', licenseShow: 'Texte de la licence', licenseLoading: 'Chargement…',
    licenseReadFailed: 'Le texte de la licence n\'a pas pu être lu.', licenseSource: 'Source',
    licenseNotStated: 'Non indiquée : voir la source du fichier', licensePublicDomain: 'Domaine public',
    component_marked: 'Met en forme le Markdown des réponses',
    component_dompurify: 'Retire des réponses le HTML qui pourrait exécuter du code',
    component_highlight: 'Colore le code des réponses', component_katex: 'Affiche les formules mathématiques',
    component_pdfjs: 'Lit le texte des documents PDF',
    component_cmaps: 'Donne le texte des polices chinoises, japonaises et coréennes des documents PDF',
    component_swagger: 'Affiche la documentation interactive de l\'interface',
    program_albireo: 'Le service, l\'icône de la zone de notification et cette interface',
    program_dlib: 'Moteur d\'inférence et bibliothèque des modèles',
    program_mbedtls: 'Chiffrement du serveur HTTPS local, et signatures',
    program_httplib: 'Serveur web local et téléchargements', program_zlib: 'Compression des données',
    program_sqlite: 'Base de données du service',
    program_openvino: 'Moteur des processeurs, cartes graphiques et NPU Intel',
    program_cuda: 'Environnement d\'exécution des cartes graphiques NVIDIA',
    program_cudnn: 'Bibliothèque de réseaux de neurones de NVIDIA',
    program_libpng: 'Lecture des images PNG par les moteurs',
    program_libjpeg: 'Lecture des images JPEG par les moteurs',
    program_pico: 'Lecture des réponses à voix haute, avec ses voix de six langues',
    program_runtime: 'Environnement d\'exécution d\'un moteur',
    errorPrefix: 'Erreur : {message}', retry: 'Réessayer', cancelled: 'Interrompu.', emptyAnswer: '(aucune réponse)',
    newProjectDiscussion: 'Nouvelle discussion dans {name}',
    moveTo: 'Déplacer vers', none: 'Aucun', searchIn: 'Rechercher dans les discussions', 
    suggest_general_1: 'Expliquer une notion|Comment fonctionne la cryptographie à clé publique, avec une analogie simple ?',
    suggest_general_2: 'Rédiger|Rédige un courriel clair et courtois pour reporter une réunion à la semaine prochaine.',
    suggest_general_3: 'Résumer|Résume le document joint en cinq points clés.',
    suggest_general_4: 'Planifier|Prépare un plan de deux semaines pour apprendre les bases des statistiques.',
    suggest_code_1: 'Relire du code|Relis cette fonction et signale les bogues et les constructions risquées.',
    suggest_code_2: 'Écrire une fonction|Écris une fonction C++14 qui analyse une date ISO 8601.',
    suggest_code_3: 'Expliquer une erreur|Explique cette erreur de compilation et comment la corriger.',
    suggest_code_4: 'Écrire des tests|Écris des tests unitaires couvrant les cas limites d\'un découpeur de chaînes.',
    suggest_security_1: 'Analyser un journal|Analyse ces journaux d\'authentification et repère les activités suspectes.',
    suggest_security_2: 'Durcir|Liste les étapes de durcissement d\'un poste Windows 11 de développement.',
    suggest_security_3: 'Modèle de menaces|Construis le modèle de menaces d\'une application web exposant une interface REST.',
    suggest_security_4: 'Incident|Rédige une liste de contrôle de réponse à une infection par rançongiciel.'
  },
  de: {
    newChat: 'Neuer Chat', incognito: 'Inkognito', incognitoBanner: 'Inkognito-Unterhaltung: In diesem Browser wird nichts gespeichert.',
    incognitoStart: 'Inkognito-Unterhaltung beginnen', search: 'Unterhaltungen durchsuchen', projects: 'Projekte',
    newProject: 'Neues Projekt', discussions: 'Unterhaltungen', pinned: 'Angeheftet', today: 'Heute', yesterday: 'Gestern',
    week: 'Letzte 7 Tage', month: 'Letzte 30 Tage', older: 'Älter', noDiscussions: 'Noch keine Unterhaltungen',
    noResults: 'Keine Ergebnisse', settings: 'Einstellungen', api: 'API', about: 'Info',
    collapse: 'Seitenleiste ausblenden',
    role_general: 'Allgemein', role_code: 'Code', role_security: 'Cybersicherheit', role_embedding: 'RAG',
    roleHint_general: 'Fragen, Texte, Analysen, Übersetzungen', roleHint_code: 'Programmierung, Review, Fehlersuche, Tests',
    roleHint_security: 'Sicherheitsanalysen, Audits, Härtung, Vorfälle',
    roleServedBy: 'Modell: {model}', roleShared: 'Vom allgemeinen Modell übernommen',
    reasoning: 'Gründliches Nachdenken', reasoningHint: 'Das Modell denkt Schritt für Schritt nach, bevor es antwortet',
    answerRepeated: 'Antwort angehalten: Das Modell wiederholte sich.',
    agent: 'Agent', agentHint: 'Das Modell darf Werkzeuge nutzen: Berechnungen, Code, Dokumente, Dateien',
    agentNoTools: 'Das Modell dieser Funktion kann keine Werkzeuge aufrufen',
    agentNeedsReasoning: 'Schalten Sie zuerst Gründliches Nachdenken ein: Dieses Modell denkt nach, bevor es ' +
      'seine Werkzeuge aufruft',
    relayOff: 'Lokale Antwort. Klicken, um an {model} weiterzuleiten.',
    relayOn: 'An {model} weitergeleitet, außerhalb dieses Computers. Klicken, um hier zu antworten.',
    relayPseudonymized: 'Persönliche Werte pseudonymisiert.',
    relaySubstitutes: 'Antworten bleiben pseudonymisiert (Prüfung).',
    relayImagesDescribed: 'Bilder als Beschreibung gesendet.',
    relayNoTools: 'Den Modellen dieses Computers vorbehalten',
    relayWebHint: '{model} durchsucht für diese Unterhaltung das Web; sein Anbieter berechnet jede Suche.',
    relayWebPseudonymized: 'Aus, solange Pseudalis das Relais pseudonymisiert: Die Suchen würden seine Ersatzwerte suchen.',
    effort: 'Aufwand', effortDefault: 'Standard', effortDefaultIs: 'Standard ({level})',
    effortHint: 'Der Aufwand, den das externe Modell in sein Denken und seine Antwort steckt',
    effort_none: 'Keiner', effort_minimal: 'Minimal', effort_low: 'Niedrig', effort_medium: 'Mittel',
    effort_high: 'Hoch', effort_xhigh: 'Sehr hoch', effort_max: 'Maximal',
    attach: 'Dateien anhängen', send: 'Senden', stop: 'Stoppen', placeholder: 'Fragen Sie Albireo…',
    placeholderProject: 'Eine Frage zu {project}…',
    thinking: 'Denkt nach', thoughtFor: '{s} nachgedacht', thoughtBriefly: 'Kurz nachgedacht',
    toolRunning: 'läuft', toolDone: 'fertig', toolError: 'Fehler', toolInput: 'Eingabe', toolOutput: 'Ergebnis',
    toolPending: 'wird vorbereitet', toolStopped: 'gestoppt', preparingContext: 'Der Kontext wird vorbereitet…',
    replayQuestion: 'Diese Frage am Ende der Unterhaltung erneut stellen', justNow: 'gerade eben',
    tool_calculator: 'Rechner', tool_run_javascript: 'JavaScript', tool_search_documents: 'Dokumentsuche',
    tool_document_outline: 'Gliederung eines Dokuments', tool_read_document: 'Dokument lesen',
    tool_search_discussions: 'Suche in Unterhaltungen', tool_current_datetime: 'Datum und Uhrzeit',
    tool_create_file: 'Datei erstellen',
    toolHint_calculator: 'Berechnet einen arithmetischen Ausdruck exakt, Prozentangaben eingeschlossen.',
    toolHint_run_javascript: 'Führt JavaScript-Code in einem isolierten Interpreter ohne Netzwerk aus, für ' +
      'Berechnungen und Daten.',
    toolHint_search_documents: 'Findet die Passagen der Dokumente der Unterhaltung und ihres Projekts, die einer ' +
      'Frage am nächsten sind.',
    toolHint_document_outline: 'Listet die Seiten, Folien, Tabellenblätter oder Abschnitte eines Dokuments auf.',
    toolHint_read_document: 'Liest einen Teil eines Dokuments: eine Seite, eine Folie, ein Tabellenblatt oder einen ' +
      'Zeichenbereich.',
    toolHint_search_discussions: 'Findet Ihre früheren Unterhaltungen, die bestimmte Wörter enthalten.',
    toolHint_current_datetime: 'Gibt Datum, Uhrzeit und Zeitzone dieses Computers an.',
    toolHint_create_file: 'Erstellt eine Textdatei, etwa Code, CSV oder Markdown, die Sie herunterladen können.',
    agentHelpTitle: 'So funktioniert der Agentenmodus',
    agentHelp: 'Mit eingeschaltetem Agenten kann das Modell beim Antworten Werkzeuge aufrufen. Es rechnet, führt ' +
      'Code aus, liest Ihre Dokumente und erstellt Dateien und antwortet dann anhand der Ergebnisse. Jeder Aufruf ' +
      'erscheint in der Antwort mit Eingabe, Ergebnis und Dauer. Bei einem Modell, das nachdenken kann, lassen ' +
      'sich Agent und Webzugriff nur mit Gründlichem Nachdenken einschalten.',
    web: 'Web', webAccess: 'Zugriff auf das Web', webHint: 'Das Modell darf im Web suchen und Webseiten lesen',
    webNoTools: 'Das Modell dieser Funktion kann keine Werkzeuge aufrufen, die der Webzugriff braucht',
    webNeedsReasoning: 'Schalten Sie zuerst Gründliches Nachdenken ein: Dieses Modell denkt nach, bevor es im ' +
      'Web sucht',
    webOffline: 'Albireo arbeitet offline: Der Webzugriff ist nicht verfügbar',
    webOff: 'Der Webzugriff ist in den Einstellungen des Albireo-Dienstes ausgeschaltet',
    webUnavailable: 'Der Albireo-Dienst bietet keinen Webzugriff',
    webHelp: 'Mit eingeschaltetem Web kann das Modell über den Albireo-Dienst in Wikipedia suchen und Webseiten ' +
      'und PDF-Dateien lesen. Es liest nur die Adressen, die Sie in Ihren Fragen schreiben, die Adressen der ' +
      'Ergebnisse seiner Suchen und die Links der Seiten, die es bereits gelesen hat. Gründliches Nachdenken, ' +
      'Agent und Web sind zu Beginn jeder neuen Unterhaltung ausgeschaltet, und jede Unterhaltung behält ihre ' +
      'eigene Wahl.',
    tool_web_search: 'Websuche', tool_fetch_page: 'Seite lesen',
    toolHint_web_search: 'Sucht in den Artikeln von Wikipedia über den Albireo-Dienst und listet die Ergebnisse ' +
      'mit ihren Adressen auf.',
    toolHint_fetch_page: 'Liest Teil für Teil eine Webseite oder eine PDF-Datei, deren Adresse die Unterhaltung ' +
      'enthält.',
    webSearchBy: 'Websuche: {provider}', provider_wikipedia: 'Wikipedia',
    afterAnswer: 'Verfügbar, sobald die Antwort geschrieben ist', answering: 'Antwort läuft…',
    unreadAnswer: 'Neue Antwort, noch nicht gelesen', scrollStart: 'Zum Anfang der Unterhaltung',
    scrollEnd: 'Zum Ende der Unterhaltung',
    busyElsewhere: 'Diese Unterhaltung wird gerade in einem anderen Tab beantwortet.',
    copyFailed: 'Der Text konnte nicht in die Zwischenablage kopiert werden.',
    errStorage: 'Der Browser hat das Speichern der Änderung abgelehnt.',
    errStorageFull: 'Der Speicher des Browsers ist voll, und die Änderung konnte nicht gespeichert werden.',
    storageDeleted: 'Der Browser hat die Datenbank von Albireo während dieses Besuchs gelöscht. Dieser Tab hält noch ' +
      '{discussions} und {projects} im Speicher: Speichern Sie sie erneut, bevor Sie ihn schließen oder neu laden.',
    storageSaveAgain: 'Erneut speichern',
    storageSavedAgain: '{discussions} und {projects} erneut in der Datenbank des Browsers gespeichert.',
    storageClosed: 'Der Browser hat die Datenbank von Albireo geschlossen und öffnet sie nicht wieder ({reason}). ' +
      'Im Moment wird nichts gespeichert; die Unterhaltungen dieses Tabs bleiben in seinem Speicher: Exportieren ' +
      'Sie sie, bevor Sie ihn schließen.',
    storageUnopened: 'Die Datenbank dieses Browsers für {origin} lässt sich nicht öffnen oder lesen ({reason}). Die ' +
      'darin gespeicherten Unterhaltungen und Projekte werden nicht angezeigt, und was dieser Besuch schreibt, ' +
      'bleibt möglicherweise nicht erhalten. Albireo hat nichts gelöscht.',
    storageExportCopy: 'Sicherungskopie exportieren',
    storageEmptied: 'Die Datenbank dieses Browsers hat {discussions} und {projects} verloren, die die ' +
      'Sicherungskopie von Albireo noch enthält, zuletzt geändert am {date}: Der Browser hat seine Datenbank ' +
      'gelöscht oder neu angelegt.',
    storageRestore: 'Wiederherstellen',
    storageRestored: '{discussions} und {projects} aus der Sicherungskopie wiederhergestellt.',
    storageRestoredPartly: '{discussions} und {projects} aus der Sicherungskopie wiederhergestellt. Unlesbare ' +
      'Kopien, die darin bleiben: {count}.',
    storageRestoreFailed: 'Die Sicherungskopie konnte nicht wiederhergestellt werden.',
    storageDropCopy: 'Sicherungskopie löschen',
    storageDropCopyText: 'Die Unterhaltungen und Projekte, die nur die Sicherungskopie enthält, werden endgültig ' +
      'gelöscht.',
    copyState: 'Sicherungskopie in diesem Browser:', copyHolds: '{discussions}, {projects}, {images}',
    backupReminder: 'Die Unterhaltungen und Projekte werden nur in diesem Browser aufbewahrt, der sie löschen kann. ' +
      'Letzte externe Sicherung: {date}. Exportieren Sie sie in eine Datei.',
    backupReminderNever: 'Die Unterhaltungen und Projekte werden nur in diesem Browser aufbewahrt, der sie löschen ' +
      'kann. Bisher wurde keine externe Sicherung erstellt. Exportieren Sie sie in eine Datei.',
    backupNow: 'Jetzt exportieren', backupLater: 'Später', backupState: 'Letzte externe Sicherung:',
    backupNone: 'noch keine',
    copyUnavailable: 'in diesem Browser nicht verfügbar',
    memoryRewritten: 'Das Gedächtnis wurde in der Sprache der Oberfläche neu geschrieben.',
    storageState: 'Speicher dieses Browsers für {origin}:', storagePersistent: 'vom Browser dauerhaft aufbewahrt',
    storageNotPersistent: 'kann vom Browser gelöscht werden, wenn der Speicherplatz knapp wird',
    storageUnknown: 'Zustand unbekannt', storageEstimate: '{used} belegt von {quota} verfügbar',
    storageHint: 'Der Browser kann diese Daten löschen, wenn der Speicherplatz knapp wird. Exportieren Sie sie ' +
      'regelmäßig mit der Schaltfläche unten.',
    readingContext: 'Kontext wird gelesen… {p} %', copy: 'Kopieren', copied: 'Kopiert',
    contextLabel: 'Kontext',
    contextUse: 'Kontext der Unterhaltung: {n} von {total} Tokens ({p} %), der Kontext des Modells, jenseits ' +
      'dessen Hälfte die ältesten Wortwechsel zusammengefasst werden',
    readAloud: 'Vorlesen', stopReading: 'Vorlesen beenden',
    readAloudFailed: 'Die Antwort kann nicht vorgelesen werden: {reason}', regenerate: 'Neu erzeugen',
    edit: 'Bearbeiten', delete: 'Löschen', save: 'Speichern', cancel: 'Abbrechen', rename: 'Umbenennen', pin: 'Anheften',
    unpin: 'Lösen', moveToProject: 'In ein Projekt verschieben', removeFromProject: 'Aus dem Projekt entfernen',
    exportMarkdown: 'Als Markdown exportieren', exportJson: 'Als JSON exportieren', deleteDiscussion: 'Diese Unterhaltung löschen?',
    deleteDiscussionText: 'Die Unterhaltung „{title}“ wird aus diesem Browser gelöscht.',
    exportAnswer: 'Diese Antwort exportieren', deleteQuestion: 'Frage und Antwort löschen',
    compacting: 'Die Unterhaltung wird verdichtet…',
    aiNotice: 'Albireo ist eine KI und kann Fehler machen.',
    errModelNotFound: 'Kein Modell bedient diese Funktion: Aktivieren Sie eines im Fenster Modelle von Albireo.',
    errContextLength: 'Die Frage passt auch gekürzt nicht in den Kontext des Modells.',
    errBinaryContent: 'Die Anfrage enthält Bytes, die kein Text sind (ein NUL-Zeichen oder Bytes ' +
      'außerhalb von UTF-8): Der Dienst weist sie zurück.',
    errUnloaded: 'Das Modell hat die Engine während seiner Antwort verlassen: Stellen Sie die Frage erneut.',
    errService: 'Der Albireo-Dienst antwortet nicht.',
    errStarting: 'Albireo startet: Stellen Sie die Frage gleich noch einmal.',
    memoryTab: 'Gedächtnis', memoryEnabled: 'Unterhaltungen merken', memoryText: 'Was sich Albireo merkt',
    memoryIntro: 'Albireo führt kurze Notizen über Sie aus Ihren Unterhaltungen, private ausgenommen, und gibt sie dem Modell zu Beginn jeder Unterhaltung. Sie bleiben kurz, damit der Kontext den Fragen bleibt.',
    memorySensitive: 'Sensible Informationen behalten',
    memorySensitiveHelp: 'Standardmäßig aus: Das Modell lässt Gesundheit, Finanzen, Meinungen, Kennungen und Angaben über andere Personen weg.',
    memoryEmpty: 'Noch nichts: Die Notizen kommen aus den Unterhaltungen.',
    memorySize_one: '{n} von höchstens {max} Wörtern', memorySize_other: '{n} von höchstens {max} Wörtern',
    memoryUpdated: 'aktualisiert am {date}', memoryReset: 'Gedächtnis zurücksetzen',
    memoryLearned_one: 'Gedächtnis aktualisiert: {n} neue Information über Sie.',
    memoryLearned_other: 'Gedächtnis aktualisiert: {n} neue Informationen über Sie.',
    memoryResetText: 'Albireo vergisst seine Notizen, und die bisherigen Unterhaltungen fließen nicht mehr ein. Die Unterhaltungen selbst bleiben.',
    searchProjects: 'In den Projekten suchen', searchDiscussions: 'In den Unterhaltungen suchen',
    searchMoreProjects: 'Unter den {n} Projekten suchen…', searchMoreDiscussions: 'Unter den {n} Unterhaltungen suchen…',
    searchPlaceholder: 'Wörter, auch unvollständig…', resultsCount_one: '{n} Treffer', resultsCount_other: '{n} Treffer',
    searchHint: 'Groß- und Kleinschreibung sowie Akzente spielen keine Rolle, und ein Wort darf unvollständig sein. Zuerst die Titel, dann der Inhalt.',
    found_title: 'Titel', found_question: 'In einer Frage', found_answer: 'In einer Antwort',
    found_messages: 'In den Nachrichten', found_name: 'Name', found_description: 'Beschreibung',
    found_instructions: 'Anweisungen', found_document: 'Im Dokument „{name}“', found_discussion: 'In der Unterhaltung „{name}“',
    contextCompacted: 'Die ältesten Beiträge wurden zusammengefasst, damit sie in den Kontext des Modells passen.',
    deleteQuestionTitle: 'Diese Frage löschen?',
    deleteQuestionText: 'Die Frage und ihre Antwort verlassen die Unterhaltung, mit den an die Frage angehängten Dokumenten.',
    welcome: 'Hallo{name}', welcomeSub: 'Ihr privater Assistent. Alles läuft auf diesem Computer, nichts verlässt ihn.',
    contextTrimmed: 'Die ältesten Nachrichten wurden weggelassen, damit der Kontext des Modells ausreicht.',
    noModel: 'Kein Modell ist aktiv. Öffnen Sie das Albireo-Menü im Infobereich, um eines herunterzuladen oder zu aktivieren.',
    serviceDown: 'Der Albireo-Dienst antwortet nicht.', modelLoading: 'Das Modell wird geladen…',
    serviceStarting: 'Albireo startet…',
    instructions: 'Anweisungen',
    instructionsHelp: 'Werden dem Modell zu Beginn jeder Unterhaltung dieses Projekts gegeben. Markdown wird beim ' +
      'Schreiben dargestellt und erreicht das Modell unverändert.',
    knowledge: 'Wissen', knowledgeHelp: 'Dokumente und Bilder, die das Modell in den Unterhaltungen dieses Projekts liest.',
    addFiles: 'Dateien hinzufügen', projectName: 'Name', description: 'Beschreibung', color: 'Farbe', deleteProject: 'Projekt löschen',
    deleteProjectText: 'Das Projekt „{name}“ und seine Dokumente werden gelöscht; seine Unterhaltungen bleiben außerhalb erhalten.',
    projectDiscussions: 'Unterhaltungen des Projekts', startInProject: 'Neue Unterhaltung in diesem Projekt',
    untitled: 'Neue Unterhaltung', open: 'Öffnen',
    general: 'Allgemein', model: 'Generierung', data: 'Daten', theme: 'Design', themeAuto: 'System', themeLight: 'Hell',
    themeDark: 'Dunkel', language: 'Sprache', languageAuto: 'Automatisch', yourName: 'Ihr Name',
    yourNameHelp: 'Der Assistent verwendet ihn für die Anrede.', defaultRole: 'Standardfunktion',
    temperature: 'Temperatur',
    temperatureHelp: 'Niedrige Werte ergeben gezieltere Antworten, hohe Werte vielfältigere. Automatisch nimmt den ' +
      'Wert, den die Autoren des Modells empfehlen, oder einen üblichen Wert, wenn sie keinen angeben.',
    topP: 'Nucleus-Sampling (top-p)', maxTokens: 'Maximale Antwortlänge (Token)', maxTokensAuto: 'automatisch',
    topPHelp: 'Jedes Wort wird unter den wahrscheinlichsten gewählt, die zusammen diesen Anteil der Chancen ' +
      'ausmachen. Ein niedriger Wert ergibt vorhersehbarere Antworten. Automatisch nimmt den Wert, den die ' +
      'Autoren des Modells empfehlen, oder einen üblichen Wert, wenn sie keinen angeben.',
    topK: 'Anzahl der Kandidatenwörter (top-k)',
    topKHelp: 'Jedes Wort wird unter dieser Anzahl der wahrscheinlichsten Wörter gewählt. Eine kleine Zahl ergibt ' +
      'gleichmäßigere Antworten, und 1 nimmt immer das wahrscheinlichste Wort. 0 setzt keine Grenze, und automatisch ' +
      'nimmt den Wert, den die Autoren des Modells empfehlen, oder einen üblichen Wert, wenn sie keinen angeben.',
    sendOnEnter: 'Mit Eingabe senden, Umschalt+Eingabe für eine neue Zeile', systemPrompt: 'Globale Anweisungen',
    systemPromptHelp: 'Werden dem Modell in jeder Unterhaltung nach den Anweisungen ihres Projekts gegeben, zum ' +
      'Beispiel Ihre Rolle oder Ihr bevorzugter Stil. Markdown wird beim Schreiben dargestellt und erreicht das ' +
      'Modell unverändert.',
    exportAll: 'Alles exportieren', importAll: 'Importieren', clearAll: 'Alle Unterhaltungen und Projekte löschen',
    clearAllText: 'Alle in diesem Browser gespeicherten Unterhaltungen und Projekte werden gelöscht, mit dem ' +
      'Gedächtnis, Ihrem Namen und den globalen Anweisungen.',
    storageUsage: 'In diesem Browser gespeichert: {discussions}, {projects}, {images} ({size}).',
    imported: '{discussions} und {projects} importiert.',
    discussionsCount_one: '{n} Unterhaltung', discussionsCount_other: '{n} Unterhaltungen', projectsCount_one: '{n} Projekt',
    projectsCount_other: '{n} Projekte', imagesCount_one: '{n} Bild', imagesCount_other: '{n} Bilder',
    importFailed: 'Diese Datei ist kein Albireo-Export.',
    exportFailed: 'Der Export konnte nicht geschrieben werden: {reason}', exportUser: 'Benutzer',
    dbBlocked: 'Ein Tab einer früheren Version von Albireo hält die Daten dieses Browsers geöffnet: ' +
      'Schließen Sie ihn und laden Sie diese Seite neu.',
    tokensCount_one: '{n} Token', tokensCount_other: '{n} Token', vramWorkspace: 'Arbeitsbereich',
    errSpeechUnavailable: 'Die Sprachausgabe oder ihre Stimmen sind nicht installiert.',
    errSpeechFailed: 'Die Sprachausgabe ist fehlgeschlagen.',
    errTooManyImages: 'Die Anfrage enthält mehr Bilder, als der Dienst auf einmal liest (16).',
    errImageFormat: 'Ein Bild ist keine PNG- oder JPEG-Datei, die Formate, die der Dienst liest.',
    errEngineBusy: 'Das Modell ist mit anderen Bildern beschäftigt: Senden Sie die Frage gleich noch einmal.',
    errBusy: 'Der Dienst liest zu viele große Anfragen auf einmal: Senden Sie die Frage gleich noch einmal.',
    errCopilotToken: 'GitHub Copilot lehnt das Token des Kontos ab: Melden Sie sich auf der Seite Externes Relais ' +
      'des Fensters Modelle des Albireo-Symbols erneut an.',
    errZipInvalid: 'die Datei ist beschädigt oder nicht das Dokument, das ihr Name angibt',
    errZipCompression: 'sie verwendet ein Komprimierungsverfahren, das der Browser nicht liest',
    errXmlInvalid: 'ihr Inhalt ist beschädigt (ungültiges XML)',
    engine: 'Engine', tokensPerSecond: '{n} Token/s', version: 'Version', 
    memory: 'Arbeitsspeicher', processor: 'Prozessor', models: 'Modelle', usage: 'Nutzung der letzten 30 Tage', requests: 'Anfragen',
    usageDay: '{date}: {generated}, {read}', tokensGenerated_one: '{n} Token erzeugt',
    tokensGenerated_other: '{n} Token erzeugt', tokensRead_one: '{n} Token gelesen', tokensRead_other: '{n} Token gelesen',
    usageGenerated: 'Erzeugte Token',
    usageRead: 'Gelesene Token', usageChart: 'Erzeugte und gelesene Token pro Tag in den letzten 30 Tagen',
    tokensIn: 'Gelesene Token', tokensOut: 'Geschriebene Token', v2ram: 'Erweiterter Speicher (V²RAM)',
    vramResident: 'auf dem Gerät', vramHost: 'im Arbeitsspeicher', vramStore: 'auf dem Datenträger', 
    tooLarge: '{name} ist zu groß ({size}); die Grenze liegt bei {limit}.', unsupported: '{name}: Dieses Format kann nicht gelesen werden.',
    imageTooLarge: 'Das Bild {name} ist zu groß ({size}); die Grenze für ein Bild liegt bei {limit}.',
    tooLargeContent: '{name} kann nicht gelesen werden: Der Inhalt ist entpackt zu groß.',
    input_text: 'Text', input_image: 'Bilder', input_audio: 'Ton', input_video: 'Video',
    inputRefused: '{name}: Das Modell dieser Funktion ({model}) liest nur {inputs}; diese Datei kann nicht angehängt werden.',
    attachInputs: 'Dateien anhängen (das Modell liest: {inputs})',
    readFailed: '{name} konnte nicht gelesen werden: {error}', generatedFile: 'Vom Agenten erstellte Datei', download: 'Herunterladen',
    indexing: 'Indexierung…', indexingProgress: 'Indexierung… {p} %', indexed_one: '{n} Passage',
    indexed_other: '{n} Passagen', indexedWords_one: '{n} Passage (nach Wörtern)',
    indexedWords_other: '{n} Passagen (nach Wörtern)', tokensEstimate_one: '≈ {n} Token', tokensEstimate_other: '≈ {n} Token',
    knowledgeWhole: 'Etwa {tokens}: Die Dokumente sind kurz genug, um in jeder Unterhaltung vollständig gelesen zu ' +
      'werden.',
    knowledgeSearch: 'Etwa {tokens}: Jede Frage erhält die Passagen der Dokumente, die ihr am nächsten sind, über ' +
      'eine Suche, sodass der Kontext des Modells die Größe der Dokumente nicht begrenzt.',
    knowledgeNoVectors: 'Kein Embedding-Modell ist aktiv: Die Suche verwendet die Wörter der Dokumente.',
    legacyFormat: '{name}: Dieses Office-Format stammt aus der Zeit vor 2007; speichern Sie es als .docx, .xlsx oder .pptx.',
    pdfImagesTitle: 'PDF ohne Text',
    pdfImagesText: '{name} enthält nur Bilder, etwa eingescannte Seiten. Sein Text lässt sich nur mit Texterkennung ' +
      '(OCR) lesen, die Albireo nicht durchführt. Die Datei wurde nicht hinzugefügt.',
    pdfPagesWithoutText_one: '{name} wurde hinzugefügt, aber eine seiner {total} Seiten enthält keinen lesbaren Text, ' +
      'da sie nur aus Bildern besteht.',
    pdfPagesWithoutText_other: '{name} wurde hinzugefügt, aber {n} seiner {total} Seiten enthalten keinen lesbaren ' +
      'Text, da sie nur aus Bildern bestehen.',
    pdfPassword: '{name} ist durch ein Kennwort geschützt und kann nicht geöffnet werden. Entfernen Sie das Kennwort ' +
      'und hängen Sie die Datei erneut an.',
    pdfInvalid: '{name} ist keine gültige PDF-Datei oder ist beschädigt.',
    pdfReader: '{name} kann nicht gelesen werden, da dieser Browser den PDF-Leser von Albireo nicht ausführen kann. ' +
      'Verwenden Sie eine aktuelle Version von Microsoft Edge oder Google Chrome und laden Sie die Seite neu.',
    searchedDocument: 'durchsucht', removeAttachment: 'Dieses Dokument entfernen',
    documentTextShow: 'Den aus diesem Dokument gelesenen Text anzeigen',
    documentTextHelp: 'Der Text, den Albireo aus der Datei extrahiert hat und dem Modell gibt, so wie er gelesen ' +
      'wurde: Das Layout des Originals wird nicht angezeigt.',
    documentTextParts: 'Die Zeilen, die mit ## beginnen, markieren seine Seiten, Folien oder Tabellenblätter.',
    documentTextWhole: 'Das Modell liest es vollständig.',
    documentTextSearched: 'Das Modell erhält die Passagen, die jeder Frage am nächsten sind.',
    documentTextEmpty: 'Aus diesem Dokument wurde kein Text extrahiert.',
    documentTextMore_one: '… {n} weiteres Wort', documentTextMore_other: '… {n} weitere Wörter',
    documentWords_one: '{n} Wort', documentWords_other: '{n} Wörter',
    documentPages_one: '{n} Seite', documentPages_other: '{n} Seiten',
    documentPagesWithoutText_one: '{n} ohne lesbaren Text', documentPagesWithoutText_other: '{n} ohne lesbaren Text',
    indexingDocument: '{name} wird für die Suche indexiert…',
    notAddedImages_one: 'Nicht hinzugefügt: {names}.', notAddedImages_other: 'Nicht hinzugefügt: {names}.',
    imagesNotAdded: '{notAdded} Der Kontext einer Unterhaltung enthält höchstens {max} Bilder; freie Plätze in ' +
      'dieser: {left}. Die Bilder der ältesten Beiträge verlassen den Kontext, sobald die Unterhaltung sie ' +
      'zusammenfasst, und geben ihre Plätze frei.',
    projectImagesNotAdded: '{notAdded} Ein Projekt enthält höchstens {max} Bilder; freie Plätze in diesem: {left}.',
    notAddedItems_one: 'Nicht hinzugefügt: {names}.', notAddedItems_other: '{n} nicht hinzugefügt: {names}.',
    notAddedItemsAmong: '{n} nicht hinzugefügt, darunter {names}.',
    projectItemsNotAdded: '{notAdded} Das Wissen eines Projekts enthält höchstens {max} Elemente, Dokumente und ' +
      'Bilder; freie Plätze in diesem: {left}.',
    projectItemsCount: 'Elemente des Wissens: {n} von höchstens {max}',
    projectItemsFull: 'Das Wissen dieses Projekts hat seine Grenze von {max} Elementen erreicht: Löschen Sie welche, ' +
      'um andere hinzuzufügen.',
    replayImagesFull: 'Bilder dieser Frage: {n}; freie Plätze im Kontext dieser Unterhaltung: {left} von {max}. Die ' +
      'Bilder der ältesten Beiträge verlassen den Kontext, sobald die Unterhaltung sie zusammenfasst.',
    imagePlaces: 'freie Bildplätze im Kontext: {left} von {max}',
    imageCountTitle: 'Bilder im Kontext dieser Unterhaltung, einschließlich der noch nicht gesendeten: {n} von ' +
      'höchstens {max}',
    imageOpen: 'Bild {name} öffnen', removeImage: 'Dieses Bild entfernen', previousImage: 'Vorheriges Bild',
    nextImage: 'Nächstes Bild',
    imageOutside: 'Außerhalb des Kontexts: Dieser Beitrag wurde zusammengefasst oder weggelassen, und das Modell ' +
      'erhält dieses Bild nicht mehr.',
    imageMissing: 'Dieses Bild ist in diesem Browser nicht verfügbar.',
    imageUnreadable: 'Dieser Browser kann {name} nicht als Bild lesen. Speichern Sie es als PNG oder JPEG und hängen ' +
      'Sie es erneut an.',
    imagesNamed: 'Das Modell dieser Funktion ({model}) liest nur Text: Es erhält die Bilder dieser Unterhaltung als ' +
      'ihre Namen.',
    pastedImage: 'Eingefügtes Bild {date}',
    projectImages: 'Bilder', projectImagesCount: 'Bilder des Projekts: {n} von höchstens {max}',
    knowledgeImagesHelp: 'Das mit Albireo gelieferte Modell beschreibt jedes Bild in der Sprache der Oberfläche: die ' +
      'Art des Bildes, seinen sichtbaren Text, seine Elemente und seine Daten. Die Beschreibung fließt in die Suche ' +
      'des Projekts ein, und ein Modell, das Bilder liest, erhält auch das Bild, wenn eine Frage seine Beschreibung ' +
      'findet.',
    imageDescribing: 'Beschreibung läuft…', imageDescribed: 'Beschreibung fertig',
    imageDescriptionFailed: 'Beschreibung fehlgeschlagen',
    imageDescriptionFailedHint: 'Das Modell konnte dieses Bild nicht beschreiben: Sein Name ersetzt die Beschreibung ' +
      'bis zu einem neuen Versuch, sobald das Modell verfügbar ist oder mit der Schaltfläche Erneut versuchen.',
    found_image: 'Im Bild „{name}“',
    scanOffer: '{name} enthält nur Bilder, etwa eingescannte Seiten, und das Modell dieser Funktion liest Bilder: ' +
      'Seine Seiten können als Bilder angehängt werden. Seiten: {pages}; freie Bildplätze im Kontext dieser ' +
      'Unterhaltung: {left}.',
    scanFirstPages_one: 'Angehängt wird nur Seite 1.', scanFirstPages_other: 'Angehängt werden die Seiten 1 bis {n}.',
    scanAttach: 'Seiten als Bilder anhängen',
    scanNoRoom: '{name} enthält nur Bilder, etwa eingescannte Seiten. Seine Seiten könnten als Bilder angehängt ' +
      'werden, aber der Kontext dieser Unterhaltung hat keinen freien Bildplatz mehr (höchstens {max}). Die Bilder ' +
      'der ältesten Beiträge verlassen den Kontext, sobald die Unterhaltung sie zusammenfasst.',
    scanPageName: '{name}, Seite {n}', scanRendering: 'Die Seiten von {name} werden gezeichnet…',
    agentLimit: 'Der Agent hat nach {n} Schritten angehalten.',
    agentRepeats: 'Der Agent wiederholte seine Aufrufe: Seine Werkzeuge wurden angehalten, damit er mit den ' +
      'erhaltenen Ergebnissen antwortet.',
    agentSearchLimit: 'Der Agent hat seine {n} Suchen ausgeschöpft: Seine Werkzeuge wurden angehalten, damit er ' +
      'mit den erhaltenen Ergebnissen antwortet.',
    toolSkipped: 'nicht ausgeführt',
    aboutText: 'Albireo Community Edition führt Sprachmodelle lokal aus, auf dem Prozessor, dem Grafikprozessor oder dem neuronalen Prozessor dieses Computers, auf Basis der Open-Source-Bibliothek Dlib-Transformer-extensions.',
    thirdParty: 'Komponenten von Drittanbietern', apiDocs: 'Dokumentation der Schnittstelle', close: 'Schließen', confirm: 'Bestätigen',
    licensesTitle: 'Komponenten und Lizenzen',
    licensesIntro: 'Albireo arbeitet ohne Netzwerk: Die Bibliotheken, Programme und Modelle, auf denen es beruht, ' +
      'werden mit ihm installiert. Hier sind sie mit ihren Versionen und Lizenzen.',
    licensesWeb: 'Webanwendung',
    licensesWebHelp: 'Die Bibliotheken dieser Oberfläche, vom lokalen Dienst bereitgestellt.',
    licensesPrograms: 'Programme und Engines',
    licensesProgramsHelp: 'Die Komponenten des Dienstes und die Laufzeitumgebungen der Engines, wie die Installation ' +
      'sie mitbringt.',
    licensesProgramsNone: 'Die Lizenztexte der Programme und Engines werden mit der Installation geliefert. Diese ' +
      'Kopie von Albireo enthält keine, wie eine Entwicklungsversion.',
    licensesModels: 'Modelle',
    licensesModelsHelp: 'Jedes Modell steht unter der Lizenz seines Herausgebers, wie sein Katalogeintrag sie angibt.',
    licensesModelsNone: 'Es ist kein Modell installiert.', licenseComponent: 'Komponente', licenseVersion: 'Version',
    licenseRole: 'Aufgabe', licenseName: 'Lizenz', licenseModel: 'Modell', licensePublisher: 'Herausgeber',
    licenseFunctions: 'Funktionen', licenseShow: 'Lizenztext', licenseLoading: 'Wird geladen…',
    licenseReadFailed: 'Der Lizenztext konnte nicht gelesen werden.', licenseSource: 'Quelle',
    licenseNotStated: 'Nicht angegeben: siehe die Quelle der Datei', licensePublicDomain: 'Gemeinfrei',
    component_marked: 'Setzt das Markdown der Antworten',
    component_dompurify: 'Entfernt aus den Antworten das HTML, das Code ausführen könnte',
    component_highlight: 'Färbt den Code der Antworten', component_katex: 'Stellt die mathematischen Formeln dar',
    component_pdfjs: 'Liest den Text von PDF-Dokumenten',
    component_cmaps: 'Liefert den Text chinesischer, japanischer und koreanischer Schriften in PDF-Dokumenten',
    component_swagger: 'Zeigt die interaktive Dokumentation der Schnittstelle',
    program_albireo: 'Der Dienst, das Symbol im Infobereich und diese Oberfläche',
    program_dlib: 'Inferenz-Engine und Bibliothek der Modelle',
    program_mbedtls: 'Verschlüsselung des lokalen HTTPS-Servers und Signaturen',
    program_httplib: 'Lokaler Webserver und Downloads', program_zlib: 'Datenkompression',
    program_sqlite: 'Datenbank des Dienstes', program_openvino: 'Engine für Intel-Prozessoren, -Grafikkarten und -NPUs',
    program_cuda: 'Laufzeitumgebung der NVIDIA-Grafikkarten', program_cudnn: 'Bibliothek neuronaler Netze von NVIDIA',
    program_libpng: 'Lesen der PNG-Bilder durch die Engines',
    program_libjpeg: 'Lesen der JPEG-Bilder durch die Engines',
    program_pico: 'Vorlesen der Antworten, mit seinen Stimmen in sechs Sprachen',
    program_runtime: 'Laufzeitumgebung einer Engine',
    errorPrefix: 'Fehler: {message}', retry: 'Erneut versuchen', cancelled: 'Angehalten.', emptyAnswer: '(keine Antwort)',
    newProjectDiscussion: 'Neue Unterhaltung in {name}',
    moveTo: 'Verschieben nach', none: 'Keines', searchIn: 'In den Unterhaltungen suchen', 
    suggest_general_1: 'Begriff erklären|Wie funktioniert Public-Key-Kryptographie, mit einer einfachen Analogie?',
    suggest_general_2: 'Schreiben|Verfasse eine klare und höfliche E-Mail, um ein Treffen auf nächste Woche zu verschieben.',
    suggest_general_3: 'Zusammenfassen|Fasse das angehängte Dokument in fünf Kernpunkten zusammen.',
    suggest_general_4: 'Planen|Erstelle einen Zweiwochenplan, um die Grundlagen der Statistik zu lernen.',
    suggest_code_1: 'Code prüfen|Prüfe diese Funktion und weise auf Fehler und riskante Konstrukte hin.',
    suggest_code_2: 'Funktion schreiben|Schreibe eine C++14-Funktion, die ein ISO-8601-Datum einliest.',
    suggest_code_3: 'Fehler erklären|Erkläre diesen Compilerfehler und wie man ihn behebt.',
    suggest_code_4: 'Tests schreiben|Schreibe Unit-Tests für die Grenzfälle eines String-Tokenizers.',
    suggest_security_1: 'Protokoll analysieren|Analysiere diese Anmeldeprotokolle und finde verdächtige Aktivitäten.',
    suggest_security_2: 'Härten|Liste die Härtungsschritte für einen Windows-11-Entwicklungsrechner auf.',
    suggest_security_3: 'Bedrohungsmodell|Erstelle ein Bedrohungsmodell für eine Webanwendung mit REST-Schnittstelle.',
    suggest_security_4: 'Vorfall|Schreibe eine Checkliste für die Reaktion auf eine Ransomware-Infektion.'
  },
  it: {
    newChat: 'Nuova chat', incognito: 'In incognito', incognitoBanner: 'Conversazione in incognito: nulla viene salvato in questo browser.',
    incognitoStart: 'Avvia una conversazione in incognito', search: 'Cerca nelle conversazioni', projects: 'Progetti',
    newProject: 'Nuovo progetto', discussions: 'Conversazioni', pinned: 'Fissate', today: 'Oggi', yesterday: 'Ieri',
    week: 'Ultimi 7 giorni', month: 'Ultimi 30 giorni', older: 'Meno recenti', noDiscussions: 'Ancora nessuna conversazione',
    noResults: 'Nessun risultato', settings: 'Impostazioni', api: 'API', about: 'Informazioni',
    collapse: 'Nascondi il pannello laterale',
    role_general: 'Generale', role_code: 'Codice', role_security: 'Cybersicurezza', role_embedding: 'RAG',
    roleHint_general: 'Domande, scrittura, analisi, traduzione', roleHint_code: 'Programmazione, revisione, debug, test',
    roleHint_security: 'Analisi di sicurezza, audit, hardening, incidenti',
    roleServedBy: 'Modello: {model}', roleShared: 'Servito dal modello generale',
    reasoning: 'Ragionamento approfondito', reasoningHint: 'Il modello ragiona passo dopo passo prima di rispondere',
    answerRepeated: 'Risposta interrotta: il modello si ripeteva.',
    agent: 'Agente', agentHint: 'Il modello può usare strumenti: calcolo, codice, documenti, file',
    agentNoTools: 'Il modello di questa funzione non può chiamare strumenti',
    agentNeedsReasoning: 'Attiva prima il ragionamento approfondito: questo modello ragiona prima di chiamare i ' +
      'suoi strumenti',
    relayOff: 'Risposta locale. Fare clic per inoltrare a {model}.',
    relayOn: 'Inoltrata a {model}, fuori da questo computer. Fare clic per rispondere qui.',
    relayPseudonymized: 'Valori personali pseudonimizzati.',
    relaySubstitutes: 'Risposte lasciate pseudonimizzate (verifica).',
    relayImagesDescribed: 'Immagini inviate come descrizione.',
    relayNoTools: 'Riservato ai modelli di questo computer',
    relayWebHint: '{model} cerca sul web per questa conversazione; il suo fornitore fattura ogni ricerca.',
    relayWebPseudonymized: 'Inattivo finché Pseudalis pseudonimizza l\'inoltro: le ricerche cercherebbero i suoi sostituti.',
    effort: 'Sforzo', effortDefault: 'Predefinito', effortDefaultIs: 'Predefinito ({level})',
    effortHint: 'Lo sforzo che il modello esterno mette nel ragionamento e nella risposta',
    effort_none: 'Nessuno', effort_minimal: 'Minimo', effort_low: 'Basso', effort_medium: 'Medio', effort_high: 'Alto',
    effort_xhigh: 'Molto alto', effort_max: 'Massimo',
    attach: 'Allega file', send: 'Invia', stop: 'Interrompi', placeholder: 'Chiedi qualsiasi cosa ad Albireo…',
    placeholderProject: 'Una domanda su {project}…',
    thinking: 'Sta ragionando', thoughtFor: 'Ragionamento di {s}', thoughtBriefly: 'Breve ragionamento',
    toolRunning: 'in corso', toolDone: 'completato', toolError: 'errore', toolInput: 'Ingresso', toolOutput: 'Risultato',
    toolPending: 'in preparazione', toolStopped: 'interrotto', preparingContext: 'Preparazione del contesto…',
    replayQuestion: 'Riproporre questa domanda alla fine della conversazione', justNow: 'proprio ora',
    tool_calculator: 'Calcolatrice', tool_run_javascript: 'JavaScript', tool_search_documents: 'Ricerca nei documenti',
    tool_document_outline: 'Struttura di un documento', tool_read_document: 'Lettura di un documento',
    tool_search_discussions: 'Ricerca nelle conversazioni', tool_current_datetime: 'Data e ora',
    tool_create_file: 'Creazione di file',
    toolHint_calculator: 'Calcola esattamente un\'espressione aritmetica, percentuali comprese.',
    toolHint_run_javascript: 'Esegue codice JavaScript in un interprete isolato, senza rete, per calcoli e dati.',
    toolHint_search_documents: 'Trova i passaggi dei documenti della conversazione e del suo progetto più vicini a ' +
      'una domanda.',
    toolHint_document_outline: 'Elenca le pagine, le diapositive, i fogli o le sezioni di un documento.',
    toolHint_read_document: 'Legge una parte di un documento: una pagina, una diapositiva, un foglio o un intervallo ' +
      'di caratteri.',
    toolHint_search_discussions: 'Ritrova le tue conversazioni precedenti che contengono certe parole.',
    toolHint_current_datetime: 'Indica la data, l\'ora e il fuso orario di questo computer.',
    toolHint_create_file: 'Crea un file di testo, ad esempio codice, CSV o Markdown, che puoi scaricare.',
    agentHelpTitle: 'Come funziona la modalità agente',
    agentHelp: 'Con l\'agente attivo, il modello può chiamare strumenti mentre risponde. Calcola, esegue codice, ' +
      'legge i tuoi documenti e crea file, poi risponde con i loro risultati. Ogni chiamata compare nella risposta ' +
      'con il suo ingresso, il suo risultato e la sua durata. Con un modello che sa ragionare, l\'agente e ' +
      'l\'accesso al Web si attivano con il ragionamento approfondito.',
    web: 'Web', webAccess: 'Accesso al Web', webHint: 'Il modello può cercare sul Web e leggere pagine Web',
    webNoTools: 'Il modello di questa funzione non può chiamare strumenti, che l\'accesso al Web richiede',
    webNeedsReasoning: 'Attiva prima il ragionamento approfondito: questo modello ragiona prima di cercare sul ' +
      'Web',
    webOffline: 'Albireo funziona offline: l\'accesso al Web non è disponibile',
    webOff: 'L\'accesso al Web è disattivato nelle impostazioni del servizio Albireo',
    webUnavailable: 'Il servizio Albireo non offre l\'accesso al Web',
    webHelp: 'Con il Web attivo, il modello può cercare su Wikipedia e leggere pagine Web e file PDF tramite il ' +
      'servizio Albireo. Legge solo gli indirizzi che scrivi nelle tue domande, quelli dei risultati delle sue ' +
      'ricerche e i link delle pagine che ha già letto. Il ragionamento approfondito, l\'agente e il Web sono ' +
      'disattivati all\'inizio di ogni nuova conversazione, e ogni conversazione mantiene la propria scelta.',
    tool_web_search: 'Ricerca sul Web', tool_fetch_page: 'Lettura di una pagina',
    toolHint_web_search: 'Cerca negli articoli di Wikipedia tramite il servizio Albireo ed elenca i risultati con ' +
      'i loro indirizzi.',
    toolHint_fetch_page: 'Legge, parte per parte, una pagina Web o un file PDF il cui indirizzo è nella ' +
      'conversazione.',
    webSearchBy: 'Ricerca sul Web: {provider}', provider_wikipedia: 'Wikipedia',
    afterAnswer: 'Disponibile una volta scritta la risposta', answering: 'Risposta in corso…',
    unreadAnswer: 'Nuova risposta, non ancora letta', scrollStart: 'Vai all\'inizio della conversazione',
    scrollEnd: 'Vai alla fine della conversazione',
    busyElsewhere: 'Questa conversazione sta ricevendo una risposta in un\'altra scheda.',
    copyFailed: 'Non è stato possibile copiare il testo negli appunti.',
    errStorage: 'Il browser ha rifiutato di salvare la modifica.',
    errStorageFull: 'Lo spazio del browser è pieno, e la modifica non è stata salvata.',
    storageDeleted: 'Il browser ha eliminato il database di Albireo durante questa visita. Questa scheda conserva ' +
      'ancora in memoria {discussions} e {projects}: salvali di nuovo prima di chiuderla o ricaricarla.',
    storageSaveAgain: 'Salva di nuovo',
    storageSavedAgain: '{discussions} e {projects} salvati di nuovo nel database del browser.',
    storageClosed: 'Il browser ha chiuso il database di Albireo e non lo riapre ({reason}). Per ora non viene ' +
      'salvato nulla; le conversazioni di questa scheda restano nella sua memoria: esportale prima di chiuderla.',
    storageUnopened: 'Il database di questo browser per {origin} non si apre o non si legge ({reason}). Le ' +
      'conversazioni e i progetti che contiene non vengono mostrati, e ciò che questa visita scrive potrebbe non ' +
      'essere conservato. Albireo non ha eliminato nulla.',
    storageExportCopy: 'Esporta la copia di riserva',
    storageEmptied: 'Il database di questo browser ha perso {discussions} e {projects} che la copia di riserva di ' +
      'Albireo contiene ancora, modificati l\'ultima volta il {date}: il browser ha eliminato o ricreato il suo ' +
      'database.',
    storageRestore: 'Ripristina', storageRestored: '{discussions} e {projects} ripristinati dalla copia di riserva.',
    storageRestoredPartly: '{discussions} e {projects} ripristinati dalla copia di riserva. Copie illeggibili, ' +
      'che vi restano: {count}.',
    storageRestoreFailed: 'Non è stato possibile ripristinare la copia di riserva.',
    storageDropCopy: 'Elimina la copia di riserva',
    storageDropCopyText: 'Le conversazioni e i progetti che solo la copia di riserva contiene saranno eliminati ' +
      'definitivamente.',
    copyState: 'Copia di riserva in questo browser:', copyHolds: '{discussions}, {projects}, {images}',
    backupReminder: 'Le conversazioni e i progetti sono conservati solo in questo browser, che può cancellarli. ' +
      'Ultimo salvataggio esterno: {date}. Esportali in un file.',
    backupReminderNever: 'Le conversazioni e i progetti sono conservati solo in questo browser, che può ' +
      'cancellarli. Nessun salvataggio esterno è stato ancora fatto. Esportali in un file.',
    backupNow: 'Esporta ora', backupLater: 'Più tardi', backupState: 'Ultimo salvataggio esterno:',
    backupNone: 'nessuno per ora',
    copyUnavailable: 'non disponibile in questo browser',
    memoryRewritten: 'Memoria riscritta nella lingua dell\'interfaccia.',
    storageState: 'Archiviazione di questo browser per {origin}:', storagePersistent: 'conservata dal browser',
    storageNotPersistent: 'può essere cancellata dal browser quando il disco ha poco spazio',
    storageUnknown: 'stato sconosciuto', storageEstimate: '{used} usati su {quota} disponibili',
    storageHint: 'Il browser può cancellare questi dati quando il disco ha poco spazio. Esportali regolarmente con ' +
      'il pulsante qui sotto.',
    readingContext: 'Lettura del contesto… {p}%', copy: 'Copia', copied: 'Copiato',
    contextLabel: 'Contesto',
    contextUse: 'Contesto della conversazione: {n} token su {total} ({p}%), il contesto del modello, oltre la cui ' +
      'metà gli scambi più vecchi vengono riassunti',
    readAloud: 'Leggi ad alta voce', stopReading: 'Interrompi la lettura',
    readAloudFailed: 'La risposta non può essere letta ad alta voce: {reason}', regenerate: 'Rigenera',
    edit: 'Modifica', delete: 'Elimina', save: 'Salva', cancel: 'Annulla', rename: 'Rinomina', pin: 'Fissa', unpin: 'Sblocca',
    moveToProject: 'Sposta in un progetto', removeFromProject: 'Rimuovi dal progetto', exportMarkdown: 'Esporta in Markdown',
    exportJson: 'Esporta in JSON', deleteDiscussion: 'Eliminare questa conversazione?',
    deleteDiscussionText: 'La conversazione «{title}» sarà eliminata da questo browser.',
    exportAnswer: 'Esporta questa risposta', deleteQuestion: 'Elimina la domanda e la sua risposta',
    compacting: 'Compressione della conversazione…',
    aiNotice: 'Albireo è un\'IA e può commettere errori.',
    errModelNotFound: 'Nessun modello serve questa funzione: attivane uno nella finestra Modelli di Albireo.',
    errContextLength: 'La domanda non rientra nel contesto del modello, nemmeno accorciata.',
    errBinaryContent: 'La richiesta contiene byte che non sono testo (un carattere NUL o byte al di ' +
      'fuori di UTF-8): il servizio la rifiuta.',
    errUnloaded: 'Il modello ha lasciato il motore durante la risposta: poni di nuovo la domanda.',
    errService: 'Il servizio Albireo non risponde.',
    errStarting: 'Albireo si sta avviando: poni la domanda tra un istante.',
    memoryTab: 'Memoria', memoryEnabled: 'Ricorda le conversazioni', memoryText: 'Ciò che Albireo ricorda',
    memoryIntro: 'Albireo tiene brevi note su di te dalle tue conversazioni, escluse quelle private, e le dà al ' +
      'modello all\'inizio di ogni conversazione. Restano brevi per lasciare il contesto alle domande.',
    memorySensitive: 'Conserva le informazioni sensibili',
    memorySensitiveHelp: 'Disattivato per impostazione predefinita: il modello esclude salute, finanze, opinioni, identificativi e ciò che riguarda altre persone.',
    memoryEmpty: 'Ancora niente: le note vengono dalle conversazioni.', memorySize_one: '{n} parola su {max} al massimo',
    memorySize_other: '{n} parole su {max} al massimo',
    memoryUpdated: 'aggiornata il {date}', memoryReset: 'Reimposta la memoria',
    memoryLearned_one: 'Memoria aggiornata: {n} nuova informazione su di te.',
    memoryLearned_other: 'Memoria aggiornata: {n} nuove informazioni su di te.',
    memoryResetText: 'Albireo dimentica le sue note e le conversazioni passate non le alimentano più. Le conversazioni restano.',
    searchProjects: 'Cerca nei progetti', searchDiscussions: 'Cerca nelle conversazioni',
    searchMoreProjects: 'Cerca tra i {n} progetti…', searchMoreDiscussions: 'Cerca tra le {n} conversazioni…',
    searchPlaceholder: 'Parole, anche incomplete…', resultsCount_one: '{n} risultato', resultsCount_other: '{n} risultati',
    searchHint: 'Maiuscole e accenti non contano e una parola può essere incompleta. Prima i titoli, poi il contenuto.',
    found_title: 'Titolo', found_question: 'In una domanda', found_answer: 'In una risposta', found_messages: 'Nei messaggi',
    found_name: 'Nome', found_description: 'Descrizione', found_instructions: 'Istruzioni',
    found_document: 'Nel documento «{name}»', found_discussion: 'Nella conversazione «{name}»',
    contextCompacted: 'Gli scambi più vecchi sono stati riassunti per rientrare nel contesto del modello.',
    deleteQuestionTitle: 'Eliminare questa domanda?',
    deleteQuestionText: 'La domanda e la sua risposta lasciano la conversazione, con i documenti allegati alla domanda.',
    welcome: 'Ciao{name}', welcomeSub: 'Il tuo assistente privato. Tutto funziona su questo computer, nulla ne esce.',
    contextTrimmed: 'I messaggi più vecchi sono stati esclusi per rientrare nel contesto del modello.',
    noModel: 'Nessun modello è attivo. Apri il menu di Albireo nell\'area di notifica per scaricarne o attivarne uno.',
    serviceDown: 'Il servizio Albireo non risponde.', modelLoading: 'Caricamento del modello…',
    serviceStarting: 'Avvio di Albireo…',
    instructions: 'Istruzioni',
    instructionsHelp: 'Fornite al modello all\'inizio di ogni conversazione di questo progetto. Il Markdown viene ' +
      'mostrato durante la digitazione e raggiunge il modello così com\'è.',
    knowledge: 'Conoscenze', knowledgeHelp: 'Documenti e immagini che il modello legge nelle conversazioni di questo progetto.',
    addFiles: 'Aggiungi file', projectName: 'Nome', description: 'Descrizione', color: 'Colore', deleteProject: 'Elimina il progetto',
    deleteProjectText: 'Il progetto «{name}» e i suoi documenti saranno eliminati; le sue conversazioni restano fuori dal progetto.',
    projectDiscussions: 'Conversazioni del progetto', startInProject: 'Nuova conversazione in questo progetto',
    untitled: 'Nuova conversazione', open: 'Apri',
    general: 'Generale', model: 'Generazione', data: 'Dati', theme: 'Tema', themeAuto: 'Sistema', themeLight: 'Chiaro',
    themeDark: 'Scuro', language: 'Lingua', languageAuto: 'Automatica', yourName: 'Il tuo nome',
    yourNameHelp: 'L\'assistente lo usa per rivolgersi a te.', defaultRole: 'Funzione predefinita',
    temperature: 'Temperatura',
    temperatureHelp: 'Valori bassi danno risposte più mirate, valori alti risposte più varie. Automatica prende il ' +
      'valore consigliato dagli autori del modello, o un valore usuale se non ne indicano.',
    topP: 'Campionamento nucleus (top-p)', maxTokens: 'Lunghezza massima di una risposta (token)', maxTokensAuto: 'automatica',
    topPHelp: 'Ogni parola è scelta tra le più probabili, che insieme raggiungono questa quota delle possibilità. Un ' +
      'valore basso dà risposte più prevedibili. Automatica prende il valore consigliato dagli autori del ' +
      'modello, o un valore usuale se non ne indicano.',
    topK: 'Numero di parole candidate (top-k)',
    topKHelp: 'Ogni parola è scelta tra questo numero di parole più probabili. Un numero piccolo dà risposte più ' +
      'regolari, e 1 prende sempre la parola più probabile. 0 non pone limiti, e automatica prende il valore ' +
      'consigliato dagli autori del modello, o un valore usuale se non ne indicano.',
    sendOnEnter: 'Invia con Invio, Maiusc+Invio per andare a capo', systemPrompt: 'Istruzioni globali',
    systemPromptHelp: 'Fornite al modello in ogni conversazione, dopo le istruzioni del suo progetto, ad esempio il ' +
      'tuo ruolo o lo stile che preferisci. Il Markdown viene mostrato durante la digitazione e raggiunge il modello ' +
      'così com\'è.',
    exportAll: 'Esporta tutto', importAll: 'Importa', clearAll: 'Elimina tutte le conversazioni e tutti i progetti',
    clearAllText: 'Tutte le conversazioni e tutti i progetti salvati in questo browser saranno eliminati, con ' +
      'la memoria, il tuo nome e le istruzioni globali.',
    storageUsage: 'Salvati in questo browser: {discussions}, {projects}, {images} ({size}).',
    imported: '{discussions} e {projects} importati.',
    discussionsCount_one: '{n} conversazione', discussionsCount_other: '{n} conversazioni', projectsCount_one: '{n} progetto',
    projectsCount_other: '{n} progetti', imagesCount_one: '{n} immagine', imagesCount_other: '{n} immagini',
    importFailed: 'Questo file non è un\'esportazione di Albireo.',
    exportFailed: 'Non è stato possibile scrivere l\'esportazione: {reason}', exportUser: 'Utente',
    dbBlocked: 'Una scheda di una versione precedente di Albireo tiene aperti i dati di questo browser: chiudila, ' +
      'poi ricarica questa pagina.',
    tokensCount_one: '{n} token', tokensCount_other: '{n} token', vramWorkspace: 'area di lavoro',
    errSpeechUnavailable: 'La sintesi vocale o le sue voci non sono installate.',
    errSpeechFailed: 'La sintesi vocale non è riuscita.',
    errTooManyImages: 'La richiesta contiene più immagini di quante il servizio ne legga in una volta (16).',
    errImageFormat: 'Un\'immagine non è un file PNG o JPEG, i formati che il servizio legge.',
    errEngineBusy: 'Il modello è occupato con altre immagini: invia di nuovo la domanda tra un istante.',
    errBusy: 'Il servizio sta leggendo troppe richieste grandi alla volta: invia di nuovo la domanda tra un istante.',
    errCopilotToken: 'GitHub Copilot rifiuta il token dell\'account: accedi di nuovo dalla pagina Inoltro esterno ' +
      'della finestra Modelli dell\'icona di Albireo.',
    errZipInvalid: 'il file è danneggiato, o non è il documento indicato dal suo nome',
    errZipCompression: 'usa un metodo di compressione che il browser non legge',
    errXmlInvalid: 'il suo contenuto è danneggiato (XML non valido)',
    engine: 'Motore', tokensPerSecond: '{n} token/s', version: 'Versione', 
    memory: 'Memoria', processor: 'Processore', models: 'Modelli', usage: 'Utilizzo negli ultimi 30 giorni', requests: 'Richieste',
    usageDay: '{date}: {generated}, {read}', tokensGenerated_one: '{n} token generato',
    tokensGenerated_other: '{n} token generati', tokensRead_one: '{n} token letto', tokensRead_other: '{n} token letti',
    usageGenerated: 'Token generati',
    usageRead: 'Token letti', usageChart: 'Token generati e letti al giorno negli ultimi 30 giorni',
    tokensIn: 'Token letti', tokensOut: 'Token scritti', v2ram: 'Memoria estesa (V²RAM)',
    vramResident: 'sul dispositivo', vramHost: 'nella memoria di sistema', vramStore: 'su disco', 
    tooLarge: '{name} è troppo grande ({size}); il limite è {limit}.', unsupported: '{name}: questo formato non può essere letto.',
    imageTooLarge: 'L\'immagine {name} è troppo grande ({size}); il limite per un\'immagine è {limit}.',
    tooLargeContent: '{name} non può essere letto: il suo contenuto è troppo grande una volta decompresso.',
    input_text: 'testo', input_image: 'immagini', input_audio: 'audio', input_video: 'video',
    inputRefused: '{name}: il modello di questa funzione ({model}) legge solo {inputs}; questo file non può essere allegato.',
    attachInputs: 'Allega file (il modello legge: {inputs})',
    readFailed: 'Impossibile leggere {name}: {error}', generatedFile: 'File creato dall\'agente', download: 'Scarica',
    indexing: 'Indicizzazione…', indexingProgress: 'Indicizzazione… {p}%', indexed_one: '{n} passaggio',
    indexed_other: '{n} passaggi', indexedWords_one: '{n} passaggio (per parole)',
    indexedWords_other: '{n} passaggi (per parole)', tokensEstimate_one: '≈ {n} token', tokensEstimate_other: '≈ {n} token',
    knowledgeWhole: 'Circa {tokens}: i documenti sono abbastanza brevi da essere letti per intero in ogni ' +
      'conversazione.',
    knowledgeSearch: 'Circa {tokens}: ogni domanda riceve i passaggi dei documenti più vicini a essa, trovati da una ' +
      'ricerca, così che il contesto del modello non limita la dimensione dei documenti.',
    knowledgeNoVectors: 'Nessun modello di embedding è attivo: la ricerca usa le parole dei documenti.',
    legacyFormat: '{name}: questo formato Office è anteriore al 2007; salvalo come .docx, .xlsx o .pptx.',
    pdfImagesTitle: 'PDF senza testo',
    pdfImagesText: '{name} contiene solo immagini, come pagine scansionate. Il suo testo non può essere letto senza ' +
      'il riconoscimento dei caratteri (OCR), che Albireo non esegue. Il file non è stato aggiunto.',
    pdfPagesWithoutText_one: '{name} è stato aggiunto, ma una delle sue {total} pagine non ha testo leggibile perché ' +
      'contiene solo immagini.',
    pdfPagesWithoutText_other: '{name} è stato aggiunto, ma {n} delle sue {total} pagine non hanno testo leggibile ' +
      'perché contengono solo immagini.',
    pdfPassword: '{name} è protetto da una password e non può essere aperto. Rimuovi la password, poi allega di ' +
      'nuovo il file.',
    pdfInvalid: '{name} non è un file PDF valido o è danneggiato.',
    pdfReader: '{name} non può essere letto perché questo browser non può eseguire il lettore PDF di Albireo. Usa ' +
      'una versione recente di Microsoft Edge o di Google Chrome, poi ricarica la pagina.',
    searchedDocument: 'consultato tramite ricerca', removeAttachment: 'Rimuovi questo documento',
    documentTextShow: 'Mostra il testo letto da questo documento',
    documentTextHelp: 'Il testo che Albireo ha estratto dal file e che fornisce al modello, così come è stato ' +
      'letto: l\'impaginazione dell\'originale non viene mostrata.',
    documentTextParts: 'Le righe che iniziano con ## segnano le sue pagine, le sue diapositive o i suoi fogli.',
    documentTextWhole: 'Il modello lo legge per intero.',
    documentTextSearched: 'Il modello riceve i passaggi più vicini a ogni domanda.',
    documentTextEmpty: 'Da questo documento non è stato estratto alcun testo.',
    documentTextMore_one: '… {n} altra parola', documentTextMore_other: '… altre {n} parole',
    documentWords_one: '{n} parola', documentWords_other: '{n} parole',
    documentPages_one: '{n} pagina', documentPages_other: '{n} pagine',
    documentPagesWithoutText_one: '{n} senza testo leggibile',
    documentPagesWithoutText_other: '{n} senza testo leggibile',
    indexingDocument: 'Indicizzazione di {name} per la ricerca…',
    notAddedImages_one: 'Non aggiunta: {names}.', notAddedImages_other: 'Non aggiunte: {names}.',
    imagesNotAdded: '{notAdded} Il contesto di una conversazione contiene al massimo {max} immagini; posti liberi in ' +
      'questa: {left}. Le immagini degli scambi più vecchi lasciano il contesto quando la conversazione li riassume, ' +
      'liberando i loro posti.',
    projectImagesNotAdded: '{notAdded} Un progetto contiene al massimo {max} immagini; posti liberi in questo: {left}.',
    notAddedItems_one: 'Non aggiunto: {names}.', notAddedItems_other: '{n} non aggiunti: {names}.',
    notAddedItemsAmong: '{n} non aggiunti, tra cui {names}.',
    projectItemsNotAdded: '{notAdded} Le conoscenze di un progetto contengono al massimo {max} elementi, documenti e ' +
      'immagini; posti liberi in questo: {left}.',
    projectItemsCount: 'Elementi delle conoscenze: {n} su {max} al massimo',
    projectItemsFull: 'Le conoscenze di questo progetto hanno raggiunto il limite di {max} elementi: eliminatene ' +
      'alcuni per aggiungerne altri.',
    replayImagesFull: 'Immagini di questa domanda: {n}; posti liberi nel contesto di questa conversazione: {left} ' +
      'su {max}. Le immagini degli scambi più vecchi lasciano il contesto quando la conversazione li riassume.',
    imagePlaces: 'posti liberi per immagini nel contesto: {left} su {max}',
    imageCountTitle: 'Immagini nel contesto di questa conversazione, comprese quelle in attesa di invio: {n} su ' +
      '{max} al massimo',
    imageOpen: 'Apri l\'immagine {name}', removeImage: 'Rimuovi questa immagine', previousImage: 'Immagine precedente',
    nextImage: 'Immagine successiva',
    imageOutside: 'Fuori dal contesto: questo scambio è stato riassunto o escluso, e il modello non riceve più ' +
      'questa immagine.',
    imageMissing: 'Questa immagine non è disponibile in questo browser.',
    imageUnreadable: 'Questo browser non può leggere {name} come immagine. Salvala in PNG o JPEG, poi allegala di ' +
      'nuovo.',
    imagesNamed: 'Il modello di questa funzione ({model}) legge solo testo: riceve le immagini di questa ' +
      'conversazione sotto forma dei loro nomi.',
    pastedImage: 'Immagine incollata {date}',
    projectImages: 'Immagini', projectImagesCount: 'Immagini del progetto: {n} su {max} al massimo',
    knowledgeImagesHelp: 'Il modello fornito con Albireo descrive ogni immagine nella lingua dell\'interfaccia: il ' +
      'tipo di immagine, il testo visibile, gli elementi e i dati. La descrizione entra nella ricerca del progetto, ' +
      'e un modello che legge le immagini riceve anche l\'immagine quando una domanda trova la sua descrizione.',
    imageDescribing: 'Descrizione in corso…', imageDescribed: 'Descrizione pronta',
    imageDescriptionFailed: 'Descrizione non riuscita',
    imageDescriptionFailedHint: 'Il modello non ha potuto descrivere questa immagine: il suo nome sostituisce la ' +
      'descrizione fino a un nuovo tentativo, fatto appena il modello è disponibile o con il pulsante Riprova.',
    found_image: 'Nell\'immagine «{name}»',
    scanOffer: '{name} contiene solo immagini, come pagine scansionate, e il modello di questa funzione legge le ' +
      'immagini: le sue pagine possono essere allegate come immagini. Pagine: {pages}; posti liberi per immagini nel ' +
      'contesto di questa conversazione: {left}.',
    scanFirstPages_one: 'Viene allegata solo la pagina 1.',
    scanFirstPages_other: 'Le pagine allegate vanno dalla pagina 1 alla pagina {n}.',
    scanAttach: 'Allega le pagine come immagini',
    scanNoRoom: '{name} contiene solo immagini, come pagine scansionate. Le sue pagine potrebbero essere allegate ' +
      'come immagini, ma il contesto di questa conversazione non ha più posti per immagini ({max} al massimo). Le ' +
      'immagini degli scambi più vecchi lasciano il contesto quando la conversazione li riassume.',
    scanPageName: '{name}, pagina {n}', scanRendering: 'Disegno delle pagine di {name}…',
    agentLimit: 'L\'agente si è fermato dopo {n} passaggi.',
    agentRepeats: 'L\'agente ripeteva le sue chiamate: i suoi strumenti sono stati fermati perché risponda con i ' +
      'risultati ottenuti.',
    agentSearchLimit: 'L\'agente ha esaurito le sue {n} ricerche: i suoi strumenti sono stati fermati perché ' +
      'risponda con i risultati ottenuti.',
    toolSkipped: 'non eseguito',
    aboutText: 'Albireo Community Edition esegue modelli linguistici in locale, sul processore, sul processore grafico o sul processore neurale di questo computer, basandosi sulla libreria open source Dlib-Transformer-extensions.',
    thirdParty: 'Componenti di terze parti', apiDocs: 'Documentazione dell\'interfaccia', close: 'Chiudi', confirm: 'Conferma',
    licensesTitle: 'Componenti e licenze',
    licensesIntro: 'Albireo funziona senza rete: le librerie, i programmi e i modelli su cui si basa sono installati ' +
      'con esso. Eccoli, con le loro versioni e licenze.',
    licensesWeb: 'Applicazione web', licensesWebHelp: 'Le librerie di questa interfaccia, fornite dal servizio locale.',
    licensesPrograms: 'Programmi e motori',
    licensesProgramsHelp: 'I componenti del servizio e gli ambienti di esecuzione dei motori, come li fornisce ' +
      'l\'installazione.',
    licensesProgramsNone: 'I testi delle licenze dei programmi e dei motori sono forniti con l\'installazione. ' +
      'Questa copia di Albireo non ne contiene, come una versione di sviluppo.',
    licensesModels: 'Modelli',
    licensesModelsHelp: 'Ogni modello è distribuito con la licenza del suo editore, come indica la sua voce nel ' +
      'catalogo.',
    licensesModelsNone: 'Nessun modello è installato.', licenseComponent: 'Componente', licenseVersion: 'Versione',
    licenseRole: 'Ruolo', licenseName: 'Licenza', licenseModel: 'Modello', licensePublisher: 'Editore',
    licenseFunctions: 'Funzioni', licenseShow: 'Testo della licenza', licenseLoading: 'Caricamento…',
    licenseReadFailed: 'Impossibile leggere il testo della licenza.', licenseSource: 'Fonte',
    licenseNotStated: 'Non indicata: vedere la fonte del file', licensePublicDomain: 'Pubblico dominio',
    component_marked: 'Impagina il Markdown delle risposte',
    component_dompurify: 'Toglie dalle risposte l\'HTML che potrebbe eseguire codice',
    component_highlight: 'Colora il codice delle risposte', component_katex: 'Mostra le formule matematiche',
    component_pdfjs: 'Legge il testo dei documenti PDF',
    component_cmaps: 'Fornisce il testo dei caratteri cinesi, giapponesi e coreani dei documenti PDF',
    component_swagger: 'Mostra la documentazione interattiva dell\'interfaccia',
    program_albireo: 'Il servizio, l\'icona nell\'area di notifica e questa interfaccia',
    program_dlib: 'Motore di inferenza e libreria dei modelli',
    program_mbedtls: 'Cifratura del server HTTPS locale e firme', program_httplib: 'Server web locale e download',
    program_zlib: 'Compressione dei dati', program_sqlite: 'Database del servizio',
    program_openvino: 'Motore per processori, schede grafiche e NPU Intel',
    program_cuda: 'Ambiente di esecuzione delle schede grafiche NVIDIA',
    program_cudnn: 'Libreria di reti neurali di NVIDIA', program_runtime: 'Ambiente di esecuzione di un motore',
    program_libpng: 'Lettura delle immagini PNG da parte dei motori',
    program_libjpeg: 'Lettura delle immagini JPEG da parte dei motori',
    program_pico: 'Lettura ad alta voce delle risposte, con le sue voci in sei lingue',
    errorPrefix: 'Errore: {message}', retry: 'Riprova', cancelled: 'Interrotto.', emptyAnswer: '(nessuna risposta)',
    newProjectDiscussion: 'Nuova conversazione in {name}',
    moveTo: 'Sposta in', none: 'Nessuno', searchIn: 'Cerca nelle conversazioni', 
    suggest_general_1: 'Spiegare un concetto|Come funziona la crittografia a chiave pubblica, con un\'analogia semplice?',
    suggest_general_2: 'Scrivere|Scrivi un\'e-mail chiara e cortese per rinviare una riunione alla settimana prossima.',
    suggest_general_3: 'Riassumere|Riassumi il documento allegato in cinque punti chiave.',
    suggest_general_4: 'Pianificare|Prepara un piano di due settimane per imparare le basi della statistica.',
    suggest_code_1: 'Revisionare codice|Revisiona questa funzione e segnala bug e costrutti rischiosi.',
    suggest_code_2: 'Scrivere una funzione|Scrivi una funzione C++14 che analizza una data ISO 8601.',
    suggest_code_3: 'Spiegare un errore|Spiega questo errore del compilatore e come correggerlo.',
    suggest_code_4: 'Scrivere test|Scrivi test unitari che coprano i casi limite di un tokenizzatore di stringhe.',
    suggest_security_1: 'Analizzare un log|Analizza questi log di autenticazione e individua le attività sospette.',
    suggest_security_2: 'Hardening|Elenca i passaggi di hardening di una postazione Windows 11 per lo sviluppo.',
    suggest_security_3: 'Modello delle minacce|Costruisci il modello delle minacce di un\'applicazione web con interfaccia REST.',
    suggest_security_4: 'Incidente|Scrivi una checklist di risposta a un\'infezione da ransomware.'
  },
  es: {
    newChat: 'Nuevo chat', incognito: 'Incógnito', incognitoBanner: 'Conversación de incógnito: no se guarda nada en este navegador.',
    incognitoStart: 'Iniciar una conversación de incógnito', search: 'Buscar en las conversaciones', projects: 'Proyectos',
    newProject: 'Nuevo proyecto', discussions: 'Conversaciones', pinned: 'Fijadas', today: 'Hoy', yesterday: 'Ayer',
    week: 'Últimos 7 días', month: 'Últimos 30 días', older: 'Más antiguas', noDiscussions: 'Aún no hay conversaciones',
    noResults: 'Sin resultados', settings: 'Configuración', api: 'API', about: 'Acerca de',
    collapse: 'Ocultar el panel lateral',
    role_general: 'General', role_code: 'Código', role_security: 'Ciberseguridad', role_embedding: 'RAG',
    roleHint_general: 'Preguntas, redacción, análisis, traducción', roleHint_code: 'Programación, revisión, depuración, pruebas',
    roleHint_security: 'Análisis de seguridad, auditorías, bastionado, incidentes',
    roleServedBy: 'Modelo: {model}', roleShared: 'Atendido por el modelo general',
    reasoning: 'Razonamiento profundo', reasoningHint: 'El modelo razona paso a paso antes de responder',
    answerRepeated: 'Respuesta detenida: el modelo se repetía.',
    agent: 'Agente', agentHint: 'El modelo puede usar herramientas: cálculo, código, documentos, archivos',
    agentNoTools: 'El modelo de esta función no puede llamar a herramientas',
    agentNeedsReasoning: 'Active primero el razonamiento profundo: este modelo razona antes de llamar a sus ' +
      'herramientas',
    relayOff: 'Respuesta local. Haga clic para reenviar a {model}.',
    relayOn: 'Reenviada a {model}, fuera de este equipo. Haga clic para responder aquí.',
    relayPseudonymized: 'Valores personales seudonimizados.',
    relaySubstitutes: 'Respuestas dejadas seudonimizadas (comprobación).',
    relayImagesDescribed: 'Imágenes enviadas como descripción.',
    relayNoTools: 'Reservado a los modelos de este equipo',
    relayWebHint: '{model} busca en la web para esta conversación; su proveedor factura cada búsqueda.',
    relayWebPseudonymized: 'Inactivo mientras Pseudalis seudonimiza el relé: las búsquedas buscarían sus sustitutos.',
    effort: 'Esfuerzo', effortDefault: 'Predeterminado', effortDefaultIs: 'Predeterminado ({level})',
    effortHint: 'El esfuerzo que el modelo externo pone en su razonamiento y su respuesta',
    effort_none: 'Ninguno', effort_minimal: 'Mínimo', effort_low: 'Bajo', effort_medium: 'Medio', effort_high: 'Alto',
    effort_xhigh: 'Muy alto', effort_max: 'Máximo',
    attach: 'Adjuntar archivos', send: 'Enviar', stop: 'Detener', placeholder: 'Pregunte lo que quiera a Albireo…',
    placeholderProject: 'Una pregunta sobre {project}…',
    thinking: 'Pensando', thoughtFor: 'Pensó durante {s}', thoughtBriefly: 'Pensó un momento',
    toolRunning: 'en curso', toolDone: 'terminado', toolError: 'error', toolInput: 'Entrada', toolOutput: 'Resultado',
    toolPending: 'preparando', toolStopped: 'detenido', preparingContext: 'Preparando el contexto…',
    replayQuestion: 'Volver a hacer esta pregunta al final de la conversación', justNow: 'justo ahora',
    tool_calculator: 'Calculadora', tool_run_javascript: 'JavaScript', tool_search_documents: 'Búsqueda en documentos',
    tool_document_outline: 'Índice de un documento', tool_read_document: 'Lectura de un documento',
    tool_search_discussions: 'Búsqueda en conversaciones', tool_current_datetime: 'Fecha y hora',
    tool_create_file: 'Creación de archivo',
    toolHint_calculator: 'Calcula exactamente una expresión aritmética, porcentajes incluidos.',
    toolHint_run_javascript: 'Ejecuta código JavaScript en un intérprete aislado, sin red, para cálculos y datos.',
    toolHint_search_documents: 'Encuentra los pasajes de los documentos de la conversación y de su proyecto más ' +
      'cercanos a una pregunta.',
    toolHint_document_outline: 'Enumera las páginas, diapositivas, hojas o secciones de un documento.',
    toolHint_read_document: 'Lee una parte de un documento: una página, una diapositiva, una hoja o un rango de ' +
      'caracteres.',
    toolHint_search_discussions: 'Encuentra sus conversaciones anteriores que contienen ciertas palabras.',
    toolHint_current_datetime: 'Indica la fecha, la hora y la zona horaria de este ordenador.',
    toolHint_create_file: 'Crea un archivo de texto, por ejemplo código, CSV o Markdown, que puede descargar.',
    agentHelpTitle: 'Cómo funciona el modo agente',
    agentHelp: 'Con el agente activado, el modelo puede llamar a herramientas mientras responde. Calcula, ejecuta ' +
      'código, lee sus documentos y crea archivos, y luego responde con sus resultados. Cada llamada aparece en la ' +
      'respuesta con su entrada, su resultado y su duración. Con un modelo que sabe razonar, el agente y el acceso ' +
      'a la Web se activan con el razonamiento profundo.',
    web: 'Web', webAccess: 'Acceso a la Web', webHint: 'El modelo puede buscar en la Web y leer páginas web',
    webNoTools: 'El modelo de esta función no puede llamar a herramientas, que el acceso a la Web necesita',
    webNeedsReasoning: 'Active primero el razonamiento profundo: este modelo razona antes de buscar en la Web',
    webOffline: 'Albireo funciona sin conexión: el acceso a la Web no está disponible',
    webOff: 'El acceso a la Web está desactivado en la configuración del servicio Albireo',
    webUnavailable: 'El servicio Albireo no ofrece acceso a la Web',
    webHelp: 'Con la Web activada, el modelo puede buscar en Wikipedia y leer páginas web y archivos PDF a través ' +
      'del servicio Albireo. Solo lee las direcciones que usted escribe en sus preguntas, las de los resultados ' +
      'de la búsqueda y los enlaces de las páginas ya leídas. El razonamiento profundo, el agente y la Web están ' +
      'desactivados al comienzo de cada nueva conversación, y cada conversación conserva su propia elección.',
    tool_web_search: 'Búsqueda web', tool_fetch_page: 'Lectura de una página',
    toolHint_web_search: 'Busca en los artículos de Wikipedia a través del servicio Albireo y enumera los ' +
      'resultados con sus direcciones.',
    toolHint_fetch_page: 'Lee, parte por parte, una página web o un archivo PDF cuya dirección figura en la ' +
      'conversación.',
    webSearchBy: 'Búsqueda web: {provider}', provider_wikipedia: 'Wikipedia',
    afterAnswer: 'Disponible cuando la respuesta esté escrita', answering: 'Respondiendo…',
    unreadAnswer: 'Nueva respuesta, aún sin leer', scrollStart: 'Ir al principio de la conversación',
    scrollEnd: 'Ir al final de la conversación',
    busyElsewhere: 'Esta conversación está recibiendo una respuesta en otra pestaña.',
    copyFailed: 'No se pudo copiar el texto al portapapeles.',
    errStorage: 'El navegador rechazó guardar el cambio.',
    errStorageFull: 'El almacenamiento del navegador está lleno, y el cambio no se pudo guardar.',
    storageDeleted: 'El navegador eliminó la base de datos de Albireo durante esta visita. Esta pestaña conserva ' +
      'aún en memoria {discussions} y {projects}: guárdelos de nuevo antes de cerrarla o recargarla.',
    storageSaveAgain: 'Guardar de nuevo',
    storageSavedAgain: '{discussions} y {projects} guardados de nuevo en la base de datos del navegador.',
    storageClosed: 'El navegador cerró la base de datos de Albireo y no la vuelve a abrir ({reason}). Por ahora no ' +
      'se guarda nada; las conversaciones de esta pestaña permanecen en su memoria: expórtelas antes de cerrarla.',
    storageUnopened: 'La base de datos de este navegador para {origin} no se abre o no se puede leer ({reason}). ' +
      'Las conversaciones y los proyectos que contiene no se muestran, y lo que esta visita escriba puede no ' +
      'conservarse. Albireo no ha eliminado nada.',
    storageExportCopy: 'Exportar la copia de seguridad',
    storageEmptied: 'La base de datos de este navegador perdió {discussions} y {projects} que la copia de ' +
      'seguridad de Albireo aún contiene, modificados por última vez el {date}: el navegador eliminó o recreó su ' +
      'base de datos.',
    storageRestore: 'Restaurar', storageRestored: '{discussions} y {projects} restaurados desde la copia de seguridad.',
    storageRestoredPartly: '{discussions} y {projects} restaurados desde la copia de seguridad. Copias ilegibles, ' +
      'que permanecen en ella: {count}.',
    storageRestoreFailed: 'No se pudo restaurar la copia de seguridad.',
    storageDropCopy: 'Eliminar la copia de seguridad',
    storageDropCopyText: 'Las conversaciones y los proyectos que solo contiene la copia de seguridad se eliminarán ' +
      'definitivamente.',
    copyState: 'Copia de seguridad en este navegador:', copyHolds: '{discussions}, {projects}, {images}',
    backupReminder: 'Las conversaciones y los proyectos solo se conservan en este navegador, que puede borrarlos. ' +
      'Última copia externa: {date}. Expórtelos a un archivo.',
    backupReminderNever: 'Las conversaciones y los proyectos solo se conservan en este navegador, que puede ' +
      'borrarlos. Todavía no se ha hecho ninguna copia externa. Expórtelos a un archivo.',
    backupNow: 'Exportar ahora', backupLater: 'Más tarde', backupState: 'Última copia externa:',
    backupNone: 'ninguna por ahora',
    copyUnavailable: 'no disponible en este navegador',
    memoryRewritten: 'Memoria reescrita en el idioma de la interfaz.',
    storageState: 'Almacenamiento de este navegador para {origin}:', storagePersistent: 'conservado por el navegador',
    storageNotPersistent: 'el navegador puede borrarlo cuando falte espacio en el disco',
    storageUnknown: 'estado desconocido', storageEstimate: '{used} usados de {quota} disponibles',
    storageHint: 'El navegador puede borrar estos datos cuando falte espacio en el disco. Expórtelos con regularidad ' +
      'con el botón de abajo.',
    readingContext: 'Leyendo el contexto… {p} %', copy: 'Copiar', copied: 'Copiado',
    contextLabel: 'Contexto',
    contextUse: 'Contexto de la conversación: {n} tokens de {total} ({p} %), el contexto del modelo, más allá de ' +
      'cuya mitad se resumen los intercambios más antiguos',
    readAloud: 'Leer en voz alta', stopReading: 'Detener la lectura',
    readAloudFailed: 'La respuesta no se puede leer en voz alta: {reason}', regenerate: 'Regenerar',
    edit: 'Editar', delete: 'Eliminar', save: 'Guardar', cancel: 'Cancelar', rename: 'Renombrar', pin: 'Fijar', unpin: 'Desfijar',
    moveToProject: 'Mover a un proyecto', removeFromProject: 'Quitar del proyecto', exportMarkdown: 'Exportar en Markdown',
    exportJson: 'Exportar en JSON', deleteDiscussion: '¿Eliminar esta conversación?',
    deleteDiscussionText: 'La conversación «{title}» se eliminará de este navegador.',
    exportAnswer: 'Exportar esta respuesta', deleteQuestion: 'Eliminar la pregunta y su respuesta',
    compacting: 'Comprimiendo la conversación…',
    aiNotice: 'Albireo es una IA y puede cometer errores.',
    errModelNotFound: 'Ningún modelo atiende esta función: active uno en la ventana Modelos de Albireo.',
    errContextLength: 'La pregunta no cabe en el contexto del modelo, ni siquiera acortada.',
    errBinaryContent: 'La solicitud contiene bytes que no son texto (un carácter NUL o bytes fuera de ' +
      'UTF-8): el servicio la rechaza.',
    errUnloaded: 'El modelo salió del motor durante su respuesta: vuelva a hacer la pregunta.',
    errService: 'El servicio Albireo no responde.',
    errStarting: 'Albireo se está iniciando: vuelva a preguntar en un momento.',
    memoryTab: 'Memoria', memoryEnabled: 'Recordar las conversaciones', memoryText: 'Lo que Albireo recuerda',
    memoryIntro: 'Albireo guarda notas breves sobre usted a partir de sus conversaciones, salvo las privadas, y las da al modelo al comienzo de cada conversación. Siguen siendo breves para dejar el contexto a las preguntas.',
    memorySensitive: 'Conservar la información sensible',
    memorySensitiveHelp: 'Desactivado de forma predeterminada: el modelo deja fuera la salud, las finanzas, las opiniones, los identificadores y lo que concierne a otras personas.',
    memoryEmpty: 'Nada todavía: las notas proceden de las conversaciones.',
    memorySize_one: '{n} palabra de {max} como máximo', memorySize_other: '{n} palabras de {max} como máximo',
    memoryUpdated: 'actualizada el {date}', memoryReset: 'Restablecer la memoria',
    memoryLearned_one: 'Memoria actualizada: {n} nueva información sobre usted.',
    memoryLearned_other: 'Memoria actualizada: {n} nuevas informaciones sobre usted.',
    memoryResetText: 'Albireo olvida sus notas y las conversaciones pasadas ya no las alimentan. Las conversaciones se conservan.',
    searchProjects: 'Buscar en los proyectos', searchDiscussions: 'Buscar en las conversaciones',
    searchMoreProjects: 'Buscar entre los {n} proyectos…', searchMoreDiscussions: 'Buscar entre las {n} conversaciones…',
    searchPlaceholder: 'Palabras, aunque estén incompletas…', resultsCount_one: '{n} resultado',
    resultsCount_other: '{n} resultados',
    searchHint: 'Las mayúsculas y los acentos no cuentan, y una palabra puede estar incompleta. Primero los títulos, después el contenido.',
    found_title: 'Título', found_question: 'En una pregunta', found_answer: 'En una respuesta', found_messages: 'En los mensajes',
    found_name: 'Nombre', found_description: 'Descripción', found_instructions: 'Instrucciones',
    found_document: 'En el documento «{name}»', found_discussion: 'En la conversación «{name}»',
    contextCompacted: 'Los intercambios más antiguos se resumieron para caber en el contexto del modelo.',
    deleteQuestionTitle: '¿Eliminar esta pregunta?',
    deleteQuestionText: 'La pregunta y su respuesta salen de la conversación, con los documentos adjuntos a la pregunta.',
    welcome: 'Hola{name}', welcomeSub: 'Su asistente privado. Todo se ejecuta en este ordenador y nada sale de él.',
    contextTrimmed: 'Se omitieron los mensajes más antiguos para caber en el contexto del modelo.',
    noModel: 'No hay ningún modelo activo. Abra el menú de Albireo en el área de notificación para descargar o ' +
      'activar uno.',
    serviceDown: 'El servicio Albireo no responde.', modelLoading: 'Cargando el modelo…',
    serviceStarting: 'Iniciando Albireo…',
    instructions: 'Instrucciones',
    instructionsHelp: 'Se dan al modelo al comienzo de cada conversación de este proyecto. El Markdown se muestra al ' +
      'escribir y llega al modelo tal como está escrito.',
    knowledge: 'Conocimientos', knowledgeHelp: 'Documentos e imágenes que el modelo lee en las conversaciones de este proyecto.',
    addFiles: 'Añadir archivos', projectName: 'Nombre', description: 'Descripción', color: 'Color', deleteProject: 'Eliminar el proyecto',
    deleteProjectText: 'El proyecto «{name}» y sus documentos se eliminarán; sus conversaciones se conservan fuera de él.',
    projectDiscussions: 'Conversaciones del proyecto', startInProject: 'Nueva conversación en este proyecto',
    untitled: 'Nueva conversación', open: 'Abrir',
    general: 'General', model: 'Generación', data: 'Datos', theme: 'Tema', themeAuto: 'Sistema', themeLight: 'Claro',
    themeDark: 'Oscuro', language: 'Idioma', languageAuto: 'Automático', yourName: 'Su nombre',
    yourNameHelp: 'El asistente lo usa para dirigirse a usted.', defaultRole: 'Función predeterminada',
    temperature: 'Temperatura',
    temperatureHelp: 'Los valores bajos dan respuestas más precisas, los altos respuestas más variadas. ' +
      'Automática toma el valor que aconsejan los autores del modelo, o un valor habitual si no dan ninguno.',
    topP: 'Muestreo de núcleo (top-p)', maxTokens: 'Longitud máxima de una respuesta (tokens)', maxTokensAuto: 'automática',
    topPHelp: 'Cada palabra se elige entre las más probables, que juntas suman esta parte de las posibilidades. Un ' +
      'valor bajo da respuestas más previsibles. Automática toma el valor que aconsejan los autores del ' +
      'modelo, o un valor habitual si no dan ninguno.',
    topK: 'Número de palabras candidatas (top-k)',
    topKHelp: 'Cada palabra se elige entre este número de palabras más probables. Un número pequeño da respuestas ' +
      'más regulares, y 1 toma siempre la palabra más probable. 0 no fija ningún límite, y automática toma el ' +
      'valor que aconsejan los autores del modelo, o un valor habitual si no dan ninguno.',
    sendOnEnter: 'Enviar con Intro, Mayús+Intro para una línea nueva', systemPrompt: 'Instrucciones globales',
    systemPromptHelp: 'Se dan al modelo en cada conversación, después de las instrucciones de su proyecto, por ' +
      'ejemplo su función o el estilo que prefiere. El Markdown se muestra al escribir y llega al modelo tal como ' +
      'está escrito.',
    exportAll: 'Exportar todo', importAll: 'Importar', clearAll: 'Eliminar todas las conversaciones y proyectos',
    clearAllText: 'Se eliminarán todas las conversaciones y todos los proyectos guardados en este navegador, ' +
      'con la memoria, su nombre y las instrucciones globales.',
    storageUsage: 'Guardado en este navegador: {discussions}, {projects}, {images} ({size}).',
    imported: '{discussions} y {projects} importados.',
    discussionsCount_one: '{n} conversación', discussionsCount_other: '{n} conversaciones', projectsCount_one: '{n} proyecto',
    projectsCount_other: '{n} proyectos', imagesCount_one: '{n} imagen', imagesCount_other: '{n} imágenes',
    importFailed: 'Este archivo no es una exportación de Albireo.',
    exportFailed: 'No se pudo escribir la exportación: {reason}', exportUser: 'Usuario',
    dbBlocked: 'Una pestaña de una versión anterior de Albireo mantiene abiertos los datos de este navegador: ' +
      'ciérrela y vuelva a cargar esta página.',
    tokensCount_one: '{n} token', tokensCount_other: '{n} tokens', vramWorkspace: 'espacio de trabajo',
    errSpeechUnavailable: 'La síntesis de voz o sus voces no están instaladas.',
    errSpeechFailed: 'La síntesis de voz falló.',
    errTooManyImages: 'La solicitud contiene más imágenes de las que el servicio lee a la vez (16).',
    errImageFormat: 'Una imagen no es un archivo PNG o JPEG, los formatos que lee el servicio.',
    errEngineBusy: 'El modelo está ocupado con otras imágenes: vuelva a enviar la pregunta en un momento.',
    errBusy: 'El servicio está leyendo demasiadas solicitudes grandes a la vez: vuelva a enviar la pregunta en un ' +
      'momento.',
    errCopilotToken: 'GitHub Copilot rechaza el token de la cuenta: vuelva a iniciar sesión desde la página Relé ' +
      'externo de la ventana Modelos del icono de Albireo.',
    errZipInvalid: 'el archivo está dañado, o no es el documento que indica su nombre',
    errZipCompression: 'usa un método de compresión que el navegador no lee',
    errXmlInvalid: 'su contenido está dañado (XML no válido)',
    engine: 'Motor', tokensPerSecond: '{n} tokens/s', version: 'Versión', 
    memory: 'Memoria', processor: 'Procesador', models: 'Modelos', usage: 'Uso en 30 días', requests: 'Solicitudes',
    usageDay: '{date}: {generated}, {read}', tokensGenerated_one: '{n} token generado',
    tokensGenerated_other: '{n} tokens generados', tokensRead_one: '{n} token leído', tokensRead_other: '{n} tokens leídos',
    usageGenerated: 'Tokens generados',
    usageRead: 'Tokens leídos', usageChart: 'Tokens generados y leídos por día en los últimos 30 días',
    tokensIn: 'Tokens leídos', tokensOut: 'Tokens escritos', v2ram: 'Memoria ampliada (V²RAM)',
    vramResident: 'en el dispositivo', vramHost: 'en la memoria del sistema', vramStore: 'en disco', 
    tooLarge: '{name} es demasiado grande ({size}); el límite es {limit}.', unsupported: '{name}: este formato no se puede leer.',
    imageTooLarge: 'La imagen {name} es demasiado grande ({size}); el límite de una imagen es {limit}.',
    tooLargeContent: '{name} no se puede leer: su contenido es demasiado grande una vez descomprimido.',
    input_text: 'texto', input_image: 'imágenes', input_audio: 'sonido', input_video: 'vídeo',
    inputRefused: '{name}: el modelo de esta función ({model}) solo lee {inputs}; este archivo no se puede adjuntar.',
    attachInputs: 'Adjuntar archivos (el modelo lee: {inputs})',
    readFailed: 'No se pudo leer {name}: {error}', generatedFile: 'Archivo creado por el agente', download: 'Descargar',
    indexing: 'Indexando…', indexingProgress: 'Indexando… {p} %', indexed_one: '{n} pasaje', indexed_other: '{n} pasajes',
    indexedWords_one: '{n} pasaje (por palabras)', indexedWords_other: '{n} pasajes (por palabras)',
    tokensEstimate_one: '≈ {n} token', tokensEstimate_other: '≈ {n} tokens',
    knowledgeWhole: 'Alrededor de {tokens}: los documentos son lo bastante cortos para leerse enteros en cada ' +
      'conversación.',
    knowledgeSearch: 'Alrededor de {tokens}: cada pregunta recibe los pasajes de los documentos más cercanos a ella, ' +
      'hallados por una búsqueda, de modo que el contexto del modelo no limita el tamaño de los documentos.',
    knowledgeNoVectors: 'No hay ningún modelo de embeddings activo: la búsqueda usa las palabras de los documentos.',
    legacyFormat: '{name}: este formato de Office es anterior a 2007; guárdelo como .docx, .xlsx o .pptx.',
    pdfImagesTitle: 'PDF sin texto',
    pdfImagesText: '{name} solo contiene imágenes, como páginas escaneadas. Su texto no se puede leer sin ' +
      'reconocimiento de caracteres (OCR), que Albireo no realiza. El archivo no se ha añadido.',
    pdfPagesWithoutText_one: 'Se ha añadido {name}, pero una de sus {total} páginas no tiene texto legible porque ' +
      'solo contiene imágenes.',
    pdfPagesWithoutText_other: 'Se ha añadido {name}, pero {n} de sus {total} páginas no tienen texto legible porque ' +
      'solo contienen imágenes.',
    pdfPassword: '{name} está protegido con contraseña y no se puede abrir. Quite la contraseña y vuelva a adjuntar ' +
      'el archivo.',
    pdfInvalid: '{name} no es un archivo PDF válido o está dañado.',
    pdfReader: 'No se puede leer {name} porque este navegador no puede ejecutar el lector de PDF de Albireo. Use una ' +
      'versión reciente de Microsoft Edge o de Google Chrome y vuelva a cargar la página.',
    searchedDocument: 'consultado por búsqueda', removeAttachment: 'Quitar este documento',
    documentTextShow: 'Mostrar el texto leído de este documento',
    documentTextHelp: 'El texto que Albireo extrajo del archivo y que da al modelo, tal como se leyó: no se ' +
      'muestra el diseño del original.',
    documentTextParts: 'Las líneas que empiezan por ## marcan sus páginas, sus diapositivas o sus hojas.',
    documentTextWhole: 'El modelo lo lee entero.',
    documentTextSearched: 'El modelo recibe los pasajes más cercanos a cada pregunta.',
    documentTextEmpty: 'No se extrajo ningún texto de este documento.',
    documentTextMore_one: '… {n} palabra más', documentTextMore_other: '… {n} palabras más',
    documentWords_one: '{n} palabra', documentWords_other: '{n} palabras',
    documentPages_one: '{n} página', documentPages_other: '{n} páginas',
    documentPagesWithoutText_one: '{n} sin texto legible', documentPagesWithoutText_other: '{n} sin texto legible',
    indexingDocument: 'Indexando {name} para la búsqueda…',
    notAddedImages_one: 'No añadida: {names}.', notAddedImages_other: 'No añadidas: {names}.',
    imagesNotAdded: '{notAdded} El contexto de una conversación contiene como máximo {max} imágenes; plazas libres en ' +
      'esta: {left}. Las imágenes de los intercambios más antiguos salen del contexto cuando la conversación los ' +
      'resume, lo que libera sus plazas.',
    projectImagesNotAdded: '{notAdded} Un proyecto contiene como máximo {max} imágenes; plazas libres en este: {left}.',
    notAddedItems_one: 'No añadido: {names}.', notAddedItems_other: '{n} no añadidos: {names}.',
    notAddedItemsAmong: '{n} no añadidos, entre ellos {names}.',
    projectItemsNotAdded: '{notAdded} Los conocimientos de un proyecto contienen como máximo {max} elementos, ' +
      'documentos e imágenes; plazas libres en este: {left}.',
    projectItemsCount: 'Elementos de los conocimientos: {n} de {max} como máximo',
    projectItemsFull: 'Los conocimientos de este proyecto han alcanzado su límite de {max} elementos: elimine ' +
      'algunos para añadir otros.',
    replayImagesFull: 'Imágenes de esta pregunta: {n}; plazas libres en el contexto de esta conversación: {left} de ' +
      '{max}. Las imágenes de los intercambios más antiguos salen del contexto cuando la conversación los resume.',
    imagePlaces: 'plazas libres para imágenes en el contexto: {left} de {max}',
    imageCountTitle: 'Imágenes en el contexto de esta conversación, incluidas las pendientes de envío: {n} de ' +
      '{max} como máximo',
    imageOpen: 'Abrir la imagen {name}', removeImage: 'Quitar esta imagen', previousImage: 'Imagen anterior',
    nextImage: 'Imagen siguiente',
    imageOutside: 'Fuera del contexto: este intercambio se resumió u omitió, y el modelo ya no recibe esta imagen.',
    imageMissing: 'Esta imagen no está disponible en este navegador.',
    imageUnreadable: 'Este navegador no puede leer {name} como imagen. Guárdela en PNG o JPEG y adjúntela de nuevo.',
    imagesNamed: 'El modelo de esta función ({model}) solo lee texto: recibe las imágenes de esta conversación como ' +
      'sus nombres.',
    pastedImage: 'Imagen pegada {date}',
    projectImages: 'Imágenes', projectImagesCount: 'Imágenes del proyecto: {n} de {max} como máximo',
    knowledgeImagesHelp: 'El modelo incluido con Albireo describe cada imagen en el idioma de la interfaz: el tipo de ' +
      'imagen, su texto visible, sus elementos y sus datos. La descripción se suma a la búsqueda del proyecto, y un ' +
      'modelo que lee imágenes también recibe la imagen cuando una pregunta encuentra su descripción.',
    imageDescribing: 'Descripción en curso…', imageDescribed: 'Descripción lista',
    imageDescriptionFailed: 'La descripción falló',
    imageDescriptionFailedHint: 'El modelo no pudo describir esta imagen: su nombre sustituye a la descripción hasta ' +
      'un nuevo intento, que se hace en cuanto el modelo está disponible o con el botón Reintentar.',
    found_image: 'En la imagen «{name}»',
    scanOffer: '{name} solo contiene imágenes, como páginas escaneadas, y el modelo de esta función lee imágenes: ' +
      'sus páginas se pueden adjuntar como imágenes. Páginas: {pages}; plazas libres para imágenes en el contexto de ' +
      'esta conversación: {left}.',
    scanFirstPages_one: 'Solo se adjunta la página 1.',
    scanFirstPages_other: 'Las páginas adjuntas van de la página 1 a la página {n}.',
    scanAttach: 'Adjuntar las páginas como imágenes',
    scanNoRoom: '{name} solo contiene imágenes, como páginas escaneadas. Sus páginas podrían adjuntarse como ' +
      'imágenes, pero el contexto de esta conversación ya no tiene plazas para imágenes ({max} como máximo). Las ' +
      'imágenes de los intercambios más antiguos salen del contexto cuando la conversación los resume.',
    scanPageName: '{name}, página {n}', scanRendering: 'Dibujando las páginas de {name}…',
    agentLimit: 'El agente se detuvo tras {n} pasos.',
    agentRepeats: 'El agente repetía sus llamadas: sus herramientas se detuvieron para que responda con los ' +
      'resultados obtenidos.',
    agentSearchLimit: 'El agente agotó sus {n} búsquedas: sus herramientas se detuvieron para que responda con los ' +
      'resultados obtenidos.',
    toolSkipped: 'no ejecutado',
    aboutText: 'Albireo Community Edition ejecuta modelos de lenguaje localmente, en el procesador, el procesador gráfico o el procesador neuronal de este ordenador, basándose en la biblioteca de código abierto Dlib-Transformer-extensions.',
    thirdParty: 'Componentes de terceros', apiDocs: 'Documentación de la interfaz', close: 'Cerrar', confirm: 'Confirmar',
    licensesTitle: 'Componentes y licencias',
    licensesIntro: 'Albireo funciona sin red: las bibliotecas, los programas y los modelos en los que se basa se ' +
      'instalan con él. Aquí están, con sus versiones y sus licencias.',
    licensesWeb: 'Aplicación web', licensesWebHelp: 'Las bibliotecas de esta interfaz, servidas por el servicio local.',
    licensesPrograms: 'Programas y motores',
    licensesProgramsHelp: 'Los componentes del servicio y los entornos de ejecución de los motores, tal como los ' +
      'aporta la instalación.',
    licensesProgramsNone: 'Los textos de las licencias de los programas y los motores vienen con la instalación. ' +
      'Esta copia de Albireo no los contiene, como una versión de desarrollo.',
    licensesModels: 'Modelos',
    licensesModelsHelp: 'Cada modelo se distribuye con la licencia de su editor, tal como la indica su entrada del ' +
      'catálogo.',
    licensesModelsNone: 'No hay ningún modelo instalado.', licenseComponent: 'Componente', licenseVersion: 'Versión',
    licenseRole: 'Uso', licenseName: 'Licencia', licenseModel: 'Modelo', licensePublisher: 'Editor',
    licenseFunctions: 'Funciones', licenseShow: 'Texto de la licencia', licenseLoading: 'Cargando…',
    licenseReadFailed: 'No se pudo leer el texto de la licencia.', licenseSource: 'Fuente',
    licenseNotStated: 'No indicada: ver la fuente del archivo', licensePublicDomain: 'Dominio público',
    component_marked: 'Da formato al Markdown de las respuestas',
    component_dompurify: 'Quita de las respuestas el HTML que podría ejecutar código',
    component_highlight: 'Colorea el código de las respuestas', component_katex: 'Muestra las fórmulas matemáticas',
    component_pdfjs: 'Lee el texto de los documentos PDF',
    component_cmaps: 'Da el texto de las fuentes chinas, japonesas y coreanas de los documentos PDF',
    component_swagger: 'Muestra la documentación interactiva de la interfaz',
    program_albireo: 'El servicio, el icono del área de notificación y esta interfaz',
    program_dlib: 'Motor de inferencia y biblioteca de los modelos',
    program_mbedtls: 'Cifrado del servidor HTTPS local y firmas', program_httplib: 'Servidor web local y descargas',
    program_zlib: 'Compresión de datos', program_sqlite: 'Base de datos del servicio',
    program_openvino: 'Motor para procesadores, tarjetas gráficas y NPU de Intel',
    program_cuda: 'Entorno de ejecución de las tarjetas gráficas NVIDIA',
    program_cudnn: 'Biblioteca de redes neuronales de NVIDIA', program_runtime: 'Entorno de ejecución de un motor',
    program_libpng: 'Lectura de las imágenes PNG por los motores',
    program_libjpeg: 'Lectura de las imágenes JPEG por los motores',
    program_pico: 'Lectura de las respuestas en voz alta, con sus voces de seis idiomas',
    errorPrefix: 'Error: {message}', retry: 'Reintentar', cancelled: 'Detenido.', emptyAnswer: '(sin respuesta)',
    newProjectDiscussion: 'Nueva conversación en {name}',
    moveTo: 'Mover a', none: 'Ninguno', searchIn: 'Buscar en las conversaciones', 
    suggest_general_1: 'Explicar un concepto|¿Cómo funciona la criptografía de clave pública, con una analogía sencilla?',
    suggest_general_2: 'Redactar|Redacta un correo claro y cortés para aplazar una reunión a la semana que viene.',
    suggest_general_3: 'Resumir|Resume el documento adjunto en cinco puntos clave.',
    suggest_general_4: 'Planificar|Prepara un plan de dos semanas para aprender los fundamentos de la estadística.',
    suggest_code_1: 'Revisar código|Revisa esta función y señala errores y construcciones arriesgadas.',
    suggest_code_2: 'Escribir una función|Escribe una función C++14 que analice una fecha ISO 8601.',
    suggest_code_3: 'Explicar un error|Explica este error del compilador y cómo corregirlo.',
    suggest_code_4: 'Escribir pruebas|Escribe pruebas unitarias que cubran los casos límite de un tokenizador de cadenas.',
    suggest_security_1: 'Analizar un registro|Analiza estos registros de autenticación y detecta actividad sospechosa.',
    suggest_security_2: 'Bastionar|Enumera los pasos de bastionado de un puesto Windows 11 de desarrollo.',
    suggest_security_3: 'Modelo de amenazas|Construye el modelo de amenazas de una aplicación web con interfaz REST.',
    suggest_security_4: 'Incidente|Redacta una lista de comprobación de respuesta ante una infección de ransomware.'
  }
};

export const languages = [
  { code: 'en', name: 'English' }, { code: 'fr', name: 'Français' }, { code: 'de', name: 'Deutsch' },
  { code: 'it', name: 'Italiano' }, { code: 'es', name: 'Español' }
];

let current = 'en';

export function detectLanguage() {
  for (const l of navigator.languages || [navigator.language || 'en']) {
    const code = String(l).slice(0, 2).toLowerCase();
    if (texts[code]) return code;
  }
  return 'en';
}

export function setLanguage(code) {
  current = texts[code] ? code : detectLanguage();
  document.documentElement.lang = current;
}

export function language() { return current; }

// The text s with the value of each variable of vars in place of its name in braces.
function fillIn(s, vars) {
  if (vars) for (const k of Object.keys(vars)) s = s.split('{' + k + '}').join(String(vars[k]));
  return s;
}

export function t(key, vars) {
  return fillIn((texts[current] && texts[current][key]) || texts.en[key] || key, vars);
}

// The plural rules of the languages, made at their first use.
const pluralRules = {};

/*
    The text of key that agrees with the count n, its variables filled in as t fills them, n as {n} unless vars
    gives {n} itself, formatted for instance.  The text is the variant of key for the plural category of n in the
    language of the interface (Intl.PluralRules): key_one, key_other, then key_other for a category the language
    has no variant for (the "many" of the exact millions in French, Italian and Spanish), then key itself.  A
    language that has none of them falls back on English, as t does.
*/
export function tn(key, n, vars) {
  for (const code of [current, 'en']) {
    const own = texts[code] || {};
    if (!pluralRules[code]) pluralRules[code] = new Intl.PluralRules(code);
    const category = pluralRules[code].select(Number(n));
    for (const k of [key + '_' + category, key + '_other', key]) {
      if (own[k]) return fillIn(own[k], Object.assign({ n }, vars));
    }
  }
  return key;
}
