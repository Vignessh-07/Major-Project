how to run these backend :- fastapi is used to make these server it is a python based backend framework

first start the virtual enviornment 

command :- venv\Scripts\activate

if you are running these backend first time in your system 
then use these command 

command :- pip install -r requirements.txt

then to run the server use the below command 

command :- uvicorn app:app --host 0.0.0.0 --port 8001 --reload

to check the server is running or not hit the below url in browser 

url :- http://localhost:8001/docs

these backend's only function is to take image continously from frontend every 1 second 
provide the image to model (best.pt) file 
and then send the response to frontend to display whatever the result is 
