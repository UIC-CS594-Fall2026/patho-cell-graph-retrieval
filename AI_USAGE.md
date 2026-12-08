## Thought and Action Process

**The major places where I used AI are given here along with my thoughts.**
I used Claude 5.5 for almost all cases when I used AI. I made the baseline implementation in the notebook multimodalRAGbaseline.ippynb following a github repository so the first baseline RAG implementation which uses pathVQA is almost free from AI usage.

1. I was not familier with how RAG is used for images and specially to niche domains. So, I gave the following prompt to Claude 5.5 (Thinking: Extra) to better understand the overall picture.
"Do a deep research on ways and ideas on how we can apply a RAG architecture for a niche domain where we have images and we need to answer various questions about the images. Give additional insights or ideas on using dino v3 or diffusion models or adaptive RAG or vector database indexes in such a system"

I was previously fascinated by how good dino v3 is and some usage of diffusion models and use of RAG when needed. I wanted to use those so I included them in the prompt.

It created a document which I have exported here as a markdown file. (Link)

The document is a pain to read but it gave me some good insights and some relevant papers.

2. I then asked Claude 5.5 (Thinking: Medium) to give me some more insights about pathology as I felt I need to understand more about it to start.

It created another document which I have exported here as a markdown file. (Link)

The document is much shorter but was a bit difficult to understand. So I prompted it to add some primer about pathology for those who are not familier.

"for me the Retrieval in computational pathology: tasks and datasets. is too hard to understand as I am not from a medical background for example what are WSI, patch images or corpora difference between image text corpora? are the VQA images and image-text corpora images same? do all datasets contain same type of pathology images? can I use another as a retrieval dataset for another? A lot of questions"

3. I got interested in the PathRAG paper listed in the documents. I read the paper and got to know how they used cell graph to better generate answers. However, their title is a little misleading as they do not use any retrieval instead they use an expert model.

4. Right now my goal is to use the cell graph to retrieve similar images in the training portion and use their Question and Answers as descriptions to give the model.

5. Initially I implemented a baseline RAG pipeline following a youtube video related to this github repository https://github.com/krishnaik06/Agentic-LanggraphCrash-course.git

6. I added some additional functionality like using the path-vqa training subset to create the index. I used "openai/clip-vit-base-patch32" for embedding the images.

7. After some research I found a multimodal medical text and image comprehension model, " google/medgemma-4b-it" which is perfect for my use case. From the model page in huggingface, "MedGemma is a collection of Gemma 3 variants that are trained for performance on medical text and image comprehension".

8. I added the functionality to visualize examples from the test subset and check how the retrieval works (I used copilot to help me here).

9. I also added a QA with retrieval pipeline using "google/medgemma-4b-it" where it uses retrieval from the training subset index that I created earlier to answer questions in path-vqa. A simple pipeline was already there from the gihub repository I just edited it to adapt it to the dataset (I used copilot to help me here).

10. Now, with the pipeline working in the notebook I told Claude 5.5 (Thinking: Medium) to
"Now from the notebook create seperate scripts to use the part of embedding model to create embeddings from the training part and store them in FAISS as a seperate script. The part about showing the examples as another script. The part about evaluation as another script. Create a requirements.txt for libraries installed."
This should help me implement the actual retrieval with cell-graph.

11. I also created a README_LLM.md for all the information created by LLMs regarding the project.

12. For the graph similarity retrieval part the idea came from pathRAG paper
"For analyzing this, cell graphs of cancer have been generated based on pathology images showing the distinct features compared with healthy cells at the cellular level and at the tissue level Gunduz et al. (2004). Cell graphs are one kind of entity graph where nodes and edges of the graphs denote tissue entities and
their interactions. The entities can be nuclei, tissue regions, and glands. Entity graphs can simultaneously capture local entity environment and global
tissue composition, illustrating an ideal way to capture domain-specific knowledge in pathology images. Entity graphs can improve the efficiency in diagnosis
considering that only diagnostically relevant entities
have been analyzed, instead of analyzing the entire
pathology images Shaban et al. (2020). Generating
entity graphs requires a complex workflow including
stain normalization, tissue detection, entity detection, entity encoding, and constructing graph topology. HistoCartography is an open-source Python library that unifies a set of histology image manipulation tools to build entity graphs Graham et al. (2019); Ahmedt-Aristizabal et al. (2022), including
stain normalization, tissue detection, nuclei detection, tissue component detection, feature extraction, and cell graph builders."

They use cell graphs but I saw the images in pathVQA are actually not all cell images. I wanted to use something more general. So, I decided to first segment the image then use vectors to describe each segmented object. Here, I found out SAM 2 is the best for segmentation and Dinov3 is the best for describing each object. I couldnt understand how to make the graph for similarity because I actually need approximate neighbor search. I explored about graph search similarity and Delaunay triangulation intrigued me since this was taught in class. The part about comparing the graph with Fused Gromov-Wasserstein was suggested by Claude from prior research papers related to almost similar graph comparison. 

13. Then I used the following prompt to build the scripts (Claude code: Opus 5.5 Medium)
"I want to use graphs to check similar images in terms of how the entities are arranged. The main idea I have is:
First to use the SAM 2 model to find the objects
Then describe each object using DinoV3
Connect neighbouring objects with Delaunay triangulation to make a graph.
Describe each object's surroundings
Summarise each graph into a fingerprint and store it in FAISS like we did
shortlist of images with similar fingerprints.
Compare the query graph to each shortlisted graph directly using Fused Gromov-Wasserstein
Write the code to similarly use pathvqa training set.
write instructions to run in README_LLM.md"

14. To combine the two rankings from general CLIP embedding retrieval and graph retrieval I made the decision to use CLIP shortlist first (top 50) then use graph retrieval (top 5 or 10) because only graph retrieval examples didnt show much similarity upon inspection of a few examples.

15. In practice I upon viewing a few retrieval examples felt the retrieved images may be similar but since the training subset is also a VQA dataset the retrieved images and their questions and and answers were not helping much. So I looked for a pathology image captioned dataset and found ARCH to be very similar to pathVQA.

16. I indexed ARCH after checking if there are any duplicated images from the test subset of pathVQA. I wanted to retrieve from both pathVQA training subset and ARCH. So, I used the following prompt (Claude code: Opus 5.5 Medium)
"I want to use ARCH dataset as an index as well. Add the scripts to download it , put it in the same pipeline to index it, can I retrieve from both indexes?"
