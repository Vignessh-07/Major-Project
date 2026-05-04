how to run these backend :- nodejs is used to make these server it is a javascript based backend framework

if you are running these backend first time in your system 
then use these command 

command :- npm install

then to run the server use the below command 

command :- node server.js

the function of these server is the voice file coming from frontend 
process the file (convert voice into text)
send that text to gemini for intent
and depending on the intent calling the api add or delete 
gets update in inventory.json 

another function of these server is to provide all the details of inventory 
like which item when updated and shows in frontend 

another function is ocr the image is coming from the frontend processed here and adding it into inventory