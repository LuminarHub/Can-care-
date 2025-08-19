from django.urls import path
from .views import *

urlpatterns = [
    path('',LoginView.as_view(),name='login'),
    path('register/',RegView.as_view(),name='reg'),
    path('home/',MainPage.as_view(),name='main'),
    path('api/prediction/',Prediction.as_view(),name='prediction'),
    path('predict/',predict,name='predict'),
    path('history/',HistoryView.as_view(),name='history'),
    path('remove/<int:pk>/',remove_History,name='del'),
    path('logout/',custom_logout,name='logout'),
    path('chatbot/',ChatbotView.as_view(),name='bot'),
    path('article/',ArticleView.as_view(),name='article'),
    path('exercise/',ExerciseView.as_view(),name='exercise'),

    path('api/calendar/notes/',get_calendar_notes, name='get_calendar_notes'),
    path('api/calendar/notes/add/',add_calendar_note, name='add_calendar_note'),
    path('api/calendar/notes/update/<int:note_id>/',update_calendar_note, name='update_calendar_note'),
    path('api/calendar/notes/delete/<int:note_id>/',delete_calendar_note, name='delete_calendar_note'),

]

