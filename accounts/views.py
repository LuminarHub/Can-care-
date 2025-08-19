from django.shortcuts import render,redirect
from django.views.generic import TemplateView,FormView,CreateView,View
from django.urls import reverse_lazy
from django.contrib.auth import authenticate,login
from .models import *
from .forms import *
import os
import numpy as np
from django.conf import settings
from tensorflow.keras.models import load_model
from PIL import Image
from django.contrib.auth.decorators import login_required
from django.contrib.auth import logout as auth_logout
from django.utils.timezone import now
from datetime import timedelta
from django.core.paginator import Paginator

from django.core.exceptions import ValidationError
from django.http import HttpResponse
from django.shortcuts import render,redirect,get_object_or_404
from django.views.generic import TemplateView,FormView,CreateView,View
from django.urls import reverse_lazy
from django.contrib.auth import authenticate,login
from .models import *
from .forms import *
from django.contrib import messages


class LoginView(FormView):
    template_name="login.html"
    form_class=LogForm

    def post(self,request,*args,**kwargs):
        log_form=LogForm(data=request.POST)
        if log_form.is_valid():  
            us=log_form.cleaned_data.get('username')
            ps=log_form.cleaned_data.get('password')
            user=authenticate(request,username=us,password=ps)
            if user: 
                login(request,user)
                messages.success(request, "Login successful. Welcome back!")
                return redirect('main')
            else:
                messages.error(request, "Invalid username or password.")
                return render(request,'login.html',{"form":log_form})
        else:
            messages.error(request, "Please correct the errors below.")
            return render(request,'login.html',{"form":log_form}) 

        

class RegView(CreateView):
    form_class=UserForm
    template_name="reg.html"
    model=CustomUser
    success_url=reverse_lazy("login")  

    def form_valid(self, form):
        messages.success(self.request, "Registration successful. You can now log in.")
        return super().form_valid(form)

    def form_invalid(self, form):
        messages.error(self.request, "There was an error with your registration. Please try again.")
        return super().form_invalid(form)
 


class MainPage(TemplateView):
    template_name = 'home.html'
    

class Prediction(TemplateView):
    template_name = 'prediction.html'
    

   
# class CheckUpView(View):
#     def get(self, request):
#         return render(request, "checkup.html")
#     def post(self, request):
#         image = request.FILES.get('image')     
#         if not image:
#             return render(request, "checkup.html", {'error': 'Please upload an image.'})
#         cat=classify_image(model_path,image)
#         return render(request,"checkup.html",{'response': cat})
    


from django.contrib.auth import logout as auth_logout


class HistoryView(TemplateView):
    template_name = 'history.html'

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        
        user = self.request.user
        query_params = self.request.GET

        # Get initial queryset
        history_qs = History.objects.filter(user=user).order_by('-timestamp')

        # Filtering by date range
        date_range = query_params.get('date_range', 'all')
        if date_range == "last_7_days":
            history_qs = history_qs.filter(timestamp__gte=now() - timedelta(days=7))
        elif date_range == "last_30_days":
            history_qs = history_qs.filter(timestamp__gte=now() - timedelta(days=30))
        elif date_range == "last_3_months":
            history_qs = history_qs.filter(timestamp__gte=now() - timedelta(days=90))

        # Filtering by model type
        model_type = query_params.get('model_type', '')
        if model_type and model_type != "All Models":
            history_qs = history_qs.filter(model_key=model_type)

        # Search by user input
        search_query = query_params.get('search', '')
        if search_query:
            history_qs = history_qs.filter(result__icontains=search_query)

        # Pagination
        paginator = Paginator(history_qs, 10)  # 10 items per page
        page_number = query_params.get('page', 1)
        history_page = paginator.get_page(page_number)

        context['history'] = history_page
        context['page_obj'] = history_page
        return context
    

def custom_logout(request):
    auth_logout(request)
    return redirect('login')

models = {
    "Brain_tumor": {
        "model": load_model("models/BrainTumor.h5"),
        "class_labels": ['glioma', 'meningioma', 'notumor', 'pituitary'],
        "input_shape": (224, 224,3)
    },
    "Kidney_cancer": {
        "model": load_model("models/Kidney_Cancer.keras"),
        "class_labels": ['Cyst', 'Normal', 'Stone', 'Tumor'],
        "input_shape": (224, 224,3)
    },
    "Lung_cancer": {
        "model": load_model("models/Lung_Cancer.keras"),
        "class_labels": ['adenocarcinoma','benign','squamous_cell_carcinoma'],
        "input_shape": (224, 224,3)
    },
    "Skin_cancer": {
        "model": load_model("models/Skin_Cancer.keras"),
        "class_labels": ['benign','malignant'],
        "input_shape": (224, 224,3)
    },
    "Breast_cancer": {
        "model": load_model("models/Breast_Cancer.keras"),
        "class_labels": ['benign','malignant','normal'],
        "input_shape": (224, 224,3)
    }
}


import cv2
import numpy as np

def preprocess_image(imagefile, model_key):
    # Read the uploaded image file
    img = imagefile.read()  # This reads the uploaded file
    img_array = np.frombuffer(img, np.uint8)  # Convert the uploaded file into numpy array
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)  # Decode the image array

    # Get the model input shape, typically (224, 224, 3)
    model_info = models.get(model_key)
    input_shape = model_info["input_shape"]  # (224, 224, 3) for most models

    # Resize image to match model's expected input shape (224, 224, 3)
    img = cv2.resize(img, (input_shape[0], input_shape[1]))  # Resize to (224, 224)

    # If the model expects grayscale (e.g., (224, 224, 1)), convert to grayscale
    if len(input_shape) == 3 and input_shape[2] == 1:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = np.expand_dims(img, axis=-1)  # Add the channel dimension

    # Normalize the image (e.g., rescale pixel values between 0 and 1)
    img_array = np.array(img)
    img_array = img_array.reshape(1, *input_shape)  # Reshape to (1, height, width, channels)
    img_array = img_array / 255.0  # Normalize to [0, 1]
    
    return img_array

@login_required
def predict(request):
    if request.method == "POST":
        try:
            model_key = request.POST.get("model_key")
            imagefile = request.FILES.get("imagefile")

            if not model_key or not imagefile:
                messages.error(request, "Model key and image file are required.")
                return render(request, "prediction.html")

            model = models[model_key]["model"]
            class_labels = models[model_key]["class_labels"]

            img_array = preprocess_image(imagefile, model_key)
            predictions = model.predict(img_array)
            class_index = np.argmax(predictions)
            confidence = predictions[0][class_index] * 100
            prediction_result = class_labels[class_index]

            prediction = History.objects.create(
                user=request.user,
                model_key=model_key,
                result=prediction_result,
                image=imagefile,
            )
            
            messages.success(request, f"Prediction successful! Result: {prediction_result} ({confidence:.2f}%)")
            return render(request, "prediction.html", {
                "prediction": prediction_result,
                "confidence": f"{confidence:.2f}%",
                "image_url": prediction.image.url,
                "user": request.user,
                "model_key": model_key,
            })

        except Exception as e:
            messages.error(request, f"Prediction failed: {str(e)}")
            return render(request, "prediction.html")

    return render(request, "prediction.html")



def remove_History(req,pk):
    try:
        sub = get_object_or_404(History,id=pk)
        sub.delete()
        messages.success(req, "History entry removed successfully.")
        return redirect('history')
    except Exception as e:
        messages.error(req, f"Failed to remove history: {str(e)}")
        return redirect('history')

    
import re
import groq
    
client = groq.Client(api_key="")


def get_groq_response(user_input):
    """
    Communicate with the GROQ chatbot to get a response based on user input.
    """
    system_prompt = {
        "role": "system",
        "content": "You are a helpful assistant.Cancer details."
    }

    chat_history = [system_prompt]

    # Append user input to the chat history
    chat_history.append({"role": "user", "content": user_input})

    # Get response from GROQ API
    chat_completion = client.chat.completions.create(
        model="llama3-70b-8192",
        messages=chat_history,
        max_tokens=100,
        temperature=1.2
    )

    response = chat_completion.choices[0].message.content
    print(response)
    # Format response (convert **bold** to <b>bold</b>)
    response = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', response)

    return response

import json
from django.http import JsonResponse

class ChatbotView(View):
    def get(self, request):
        return render(request, "chatbot.html")
    def post(self, request): 
        try:
            body = json.loads(request.body)
            user_input = body.get('userInput')
        except json.JSONDecodeError as e:
            return JsonResponse({"error": "Invalid JSON format."})
    
        if not user_input:  # If user_input is None or empty
            print("no")
            return JsonResponse({"error": "No user input provided."})  
        
        print("User Input:", user_input)
        
        static_responses = {
            "hi": "Hello! How can I assist you today?",
            "hello": "Hi there! How can I help you?",
            "how are you": "I'm just a chatbot, but I'm doing great! How about you?",
            "bye": "Goodbye! Take care.",
            "whats up": "Not much, just here to help you with  queries. How can I help you today?",
        }

        lower_input = user_input.lower().strip()
        if lower_input in static_responses:
            print(static_responses[lower_input])
            return JsonResponse({'response': static_responses[lower_input]})
        
        try:
            print("Processing via GROQ")
            data = get_groq_response(user_input)
            print(data)
            treatment_list = data.split('\n')
            return JsonResponse({'response': treatment_list})
        except Exception as e:
            return JsonResponse({"error": f"Failed to get GROQ response: {str(e)}"})
        
        
class ArticleView(TemplateView):
    template_name = 'article.html'
        
class ExerciseView(TemplateView):
    template_name = 'exercise.html'
    
import json
import datetime
from django.http import JsonResponse
from django.contrib.auth.decorators import login_required
from django.views.decorators.csrf import csrf_exempt, ensure_csrf_cookie
from .models import CalendarNote



@ensure_csrf_cookie
def get_calendar_notes(request):
    """API endpoint to get all notes for the current user"""
    try:
        notes = CalendarNote.objects.filter(user=request.user)
        events = []
        
        for note in notes:
            events.append({
                'id': note.id,
                'title': note.title,
                'start': note.date.strftime('%Y-%m-%d'),
                'extendedProps': {
                    'description': note.description
                }
            })
        
        return JsonResponse(events, safe=False)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)

@csrf_exempt
def add_calendar_note(request):
    """API endpoint to add a new calendar note"""
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            title = data.get('title')
            description = data.get('description')
            date_str = data.get('date')
            
            if not title:
                return JsonResponse({'status': 'error', 'message': 'Title is required'}, status=400)
            
            if not date_str:
                return JsonResponse({'status': 'error', 'message': 'Date is required'}, status=400)
            
            # Parse the date
            try:
                date = datetime.datetime.strptime(date_str, '%Y-%m-%d').date()
            except ValueError:
                return JsonResponse({'status': 'error', 'message': 'Invalid date format'}, status=400)
            
            # Create new note
            note = CalendarNote.objects.create(
                user=request.user,
                title=title,
                description=description,
                date=date
            )
            
            return JsonResponse({
                'status': 'success',
                'id': note.id,
                'title': note.title,
                'start': note.date.strftime('%Y-%m-%d'),
                'extendedProps': {
                    'description': note.description
                }
            })
        except json.JSONDecodeError:
            return JsonResponse({'status': 'error', 'message': 'Invalid JSON'}, status=400)
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)

@csrf_exempt
def update_calendar_note(request, note_id):
    """API endpoint to update an existing calendar note"""
    if request.method == 'POST':
        try:
            note = CalendarNote.objects.get(id=note_id, user=request.user)
            data = json.loads(request.body)
            
            title = data.get('title')
            if title:
                note.title = title
            
            description = data.get('description')
            if description is not None:  # Allow empty descriptions
                note.description = description
            
            date_str = data.get('date')
            if date_str:
                try:
                    note.date = datetime.datetime.strptime(date_str, '%Y-%m-%d').date()
                except ValueError:
                    return JsonResponse({'status': 'error', 'message': 'Invalid date format'}, status=400)
            
            note.save()
            
            return JsonResponse({
                'status': 'success',
                'id': note.id,
                'title': note.title,
                'start': note.date.strftime('%Y-%m-%d'),
                'extendedProps': {
                    'description': note.description
                }
            })
        except CalendarNote.DoesNotExist:
            return JsonResponse({'status': 'error', 'message': 'Note not found'}, status=404)
        except json.JSONDecodeError:
            return JsonResponse({'status': 'error', 'message': 'Invalid JSON'}, status=400)
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)

@csrf_exempt
def delete_calendar_note(request, note_id):
    """API endpoint to delete a calendar note"""
    if request.method == 'DELETE':
        try:
            note = CalendarNote.objects.get(id=note_id, user=request.user)
            note.delete()
            return JsonResponse({'status': 'success'})
        except CalendarNote.DoesNotExist:
            return JsonResponse({'status': 'error', 'message': 'Note not found'}, status=404)
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)}, status=500)
    
    return JsonResponse({'status': 'error', 'message': 'Method not allowed'}, status=405)